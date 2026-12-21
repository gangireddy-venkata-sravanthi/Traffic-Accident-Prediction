"""
Real-Time Location-Based Journey Planning, Road Geometry Analysis,
GPS Deviation Monitoring, Weather/Road Enrichment, Precaution Recommendations,
Distance Alerts, and Journey Summary Engine for ROADSAFE AI.
"""

from datetime import datetime
import json
import math
import os
import subprocess
import time
import urllib.parse
import urllib.request

try:
    from dashboard.hybrid_engine import get_hybrid_engine
except ImportError:
    from hybrid_engine import get_hybrid_engine


# Known Indian cities & regional hubs for fast/offline geocoding fallback
KNOWN_PLACES = {
    "vadlamudi": (16.2340, 80.5530, "Vadlamudi (SH-261), Andhra Pradesh"),
    "vignan": (16.2330, 80.5508, "Vignan University, Vadlamudi, AP"),
    "guntur": (16.3067, 80.4365, "Guntur, Andhra Pradesh"),
    "tenali": (16.2428, 80.6400, "Tenali, Andhra Pradesh"),
    "vijayawada": (16.5062, 80.6480, "Vijayawada, Andhra Pradesh"),
    "bangalore": (12.9716, 77.5946, "Bengaluru, Karnataka"),
    "bengaluru": (12.9716, 77.5946, "Bengaluru, Karnataka"),
    "mysore": (12.2958, 76.6394, "Mysuru, Karnataka"),
    "mysuru": (12.2958, 76.6394, "Mysuru, Karnataka"),
    "mumbai": (19.0760, 72.8777, "Mumbai, Maharashtra"),
    "pune": (18.5204, 73.8567, "Pune, Maharashtra"),
    "delhi": (28.6139, 77.2090, "New Delhi, Delhi"),
    "gurgaon": (28.4595, 77.0266, "Gurugram, Haryana"),
    "gurugram": (28.4595, 77.0266, "Gurugram, Haryana"),
    "hyderabad": (17.3850, 78.4867, "Hyderabad, Telangana"),
    "chennai": (13.0827, 80.2707, "Chennai, Tamil Nadu"),
    "mahabalipuram": (12.6208, 80.1945, "Mahabalipuram, Tamil Nadu"),
    "kolkata": (22.5726, 88.3639, "Kolkata, West Bengal"),
    "chandigarh": (30.7333, 76.7794, "Chandigarh, Punjab"),
}

_GEOCODE_CACHE = {}
_ROUTE_CACHE = {}


def _http_get_json(url, timeout=6.0):
    req = urllib.request.Request(url, headers={"User-Agent": "RoadSafeAI/2.5 (safety-research)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        if os.name == "nt":
            proc = subprocess.run(
                [
                    "curl.exe", "-sS", "--fail",
                    "-A", "RoadSafeAI/2.5",
                    "--max-time", str(int(math.ceil(timeout))),
                    url,
                ],
                capture_output=True,
                text=True,
                timeout=timeout + 2,
            )
            if proc.returncode == 0 and proc.stdout:
                return json.loads(proc.stdout)
        raise


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(max(0.0, min(1.0, a))))


def bearing_deg(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def _signed_turn_angle(b1, b2):
    """Signed turn angle in degrees in [-180, 180]. Positive=Right, Negative=Left."""
    diff = (b2 - b1 + 540.0) % 360.0 - 180.0
    return diff


def _curve_radius_meters(p1, p2, p3):
    """Estimate horizontal curve radius (meters) from three consecutive (lat, lon) points."""
    a = haversine_km(p1[0], p1[1], p2[0], p2[1]) * 1000.0
    b = haversine_km(p2[0], p2[1], p3[0], p3[1]) * 1000.0
    c = haversine_km(p1[0], p1[1], p3[0], p3[1]) * 1000.0
    if a < 5.0 or b < 5.0 or c < 5.0:
        return 9999.0
    s = 0.5 * (a + b + c)
    area_sq = s * (s - a) * (s - b) * (s - c)
    if area_sq <= 1e-6:
        return 9999.0
    area = math.sqrt(area_sq)
    radius = (a * b * c) / (4.0 * area)
    return min(9999.0, radius)


def _point_to_segment_distance_km(lat, lon, a_lat, a_lon, b_lat, b_lon):
    """Approximate minimum Euclidean distance (km) from point to line segment in local tangent plane."""
    cos_lat = math.cos(math.radians(lat))
    kx = 111.32 * cos_lat
    ky = 111.32
    px, py = lon * kx, lat * ky
    ax, ay = a_lon * kx, a_lat * ky
    bx, by = b_lon * kx, b_lat * ky
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom <= 1e-12:
        return math.hypot(px - ax, py - ay), 0.0
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    cx, cy = ax + t * dx, ay + t * dy
    return math.hypot(px - cx, py - cy), t


def geocode_place(query):
    """Geocode a place name using Nominatim OSM with local fallback."""
    q = str(query or "").strip()
    if not q:
        return None
    low = q.lower()
    if low in _GEOCODE_CACHE:
        return _GEOCODE_CACHE[low]

    # Support direct "lat, lon" input
    if "," in q:
        parts = [p.strip() for p in q.split(",")]
        if len(parts) == 2:
            try:
                lat_v, lon_v = float(parts[0]), float(parts[1])
                if -90 <= lat_v <= 90 and -180 <= lon_v <= 180:
                    res = {"latitude": lat_v, "longitude": lon_v, "label": f"{lat_v:.4f}, {lon_v:.4f}", "source": "coordinates"}
                    _GEOCODE_CACHE[low] = res
                    return res
            except ValueError:
                pass

    # Check exact or partial known city/hub match first if simple city query
    for key, (lat_v, lon_v, label) in KNOWN_PLACES.items():
        if low == key:
            res = {"latitude": lat_v, "longitude": lon_v, "label": label, "source": "local_hub"}
            _GEOCODE_CACHE[low] = res
            return res

    # Query live OpenStreetMap Nominatim
    try:
        qs = urllib.parse.urlencode({"q": f"{q}, India" if "india" not in low else q, "format": "json", "limit": 1})
        url = f"https://nominatim.openstreetmap.org/search?{qs}"
        data = _http_get_json(url, timeout=5.0)
        if isinstance(data, list) and data:
            item = data[0]
            res = {
                "latitude": float(item["lat"]),
                "longitude": float(item["lon"]),
                "label": str(item.get("display_name", q)).split(",")[0:3],
                "source": "nominatim_osm",
            }
            res["label"] = ", ".join(res["label"])
            _GEOCODE_CACHE[low] = res
            return res
    except Exception:
        pass

    # Partial match fallback
    for key, (lat_v, lon_v, label) in KNOWN_PLACES.items():
        if key in low or low in key:
            res = {"latitude": lat_v, "longitude": lon_v, "label": label, "source": "local_hub_fallback"}
            _GEOCODE_CACHE[low] = res
            return res

    return None


def fetch_osrm_routes(start_lat, start_lon, end_lat, end_lon):
    """Fetch primary + alternative driving routes from OSRM with real road geometry & turn steps."""
    cache_key = (round(start_lat, 4), round(start_lon, 4), round(end_lat, 4), round(end_lon, 4))
    now_ts = time.time()
    cached = _ROUTE_CACHE.get(cache_key)
    if cached and (now_ts - cached["ts"]) < 300:
        return cached["routes"]

    url = (
        f"https://router.project-osrm.org/route/v1/driving/"
        f"{start_lon:.6f},{start_lat:.6f};{end_lon:.6f},{end_lat:.6f}"
        f"?overview=full&geometries=geojson&alternatives=true&steps=true"
    )
    try:
        data = _http_get_json(url, timeout=8.0)
        if data.get("code") == "Ok" and data.get("routes"):
            parsed_routes = []
            for idx, rt in enumerate(data["routes"][:3]):
                coords_lonlat = rt["geometry"]["coordinates"]
                coords = [[float(c[1]), float(c[0])] for c in coords_lonlat]
                steps = []
                for leg in rt.get("legs", []):
                    for st in leg.get("steps", []):
                        man = st.get("maneuver") or {}
                        loc = man.get("location") or [start_lon, start_lat]
                        steps.append({
                            "road_name": st.get("name") or "Corridor Segment",
                            "ref": st.get("ref") or "",
                            "distance_m": float(st.get("distance", 0.0)),
                            "duration_s": float(st.get("duration", 0.0)),
                            "maneuver_type": str(man.get("type") or "continue"),
                            "modifier": str(man.get("modifier") or "straight"),
                            "bearing_before": man.get("bearing_before"),
                            "bearing_after": man.get("bearing_after"),
                            "latitude": float(loc[1]),
                            "longitude": float(loc[0]),
                            "intersections_count": len(st.get("intersections") or []),
                        })
                parsed_routes.append({
                    "route_index": idx,
                    "route_name": "Primary Route" if idx == 0 else f"Alternative Route {idx}",
                    "distance_km": round(float(rt.get("distance", 0.0)) / 1000.0, 2),
                    "duration_min": round(float(rt.get("duration", 0.0)) / 60.0, 1),
                    "waypoints": coords,
                    "steps": steps,
                    "source": "osrm_live",
                })
            _ROUTE_CACHE[cache_key] = {"ts": now_ts, "routes": parsed_routes}
            return parsed_routes
    except Exception:
        pass

    # Fallback straight corridor interpolation if OSRM is offline
    dist = haversine_km(start_lat, start_lon, end_lat, end_lon)
    n_pts = max(12, min(40, int(dist / 2.0) + 8))
    coords = []
    for k in range(n_pts + 1):
        t = k / n_pts
        coords.append([
            round(start_lat + (end_lat - start_lat) * t, 6),
            round(start_lon + (end_lon - start_lon) * t, 6),
        ])
    fallback = [{
        "route_index": 0,
        "route_name": "Direct Corridor (Offline Fallback)",
        "distance_km": round(dist, 2),
        "duration_min": round((dist / 48.0) * 60.0, 1),
        "waypoints": coords,
        "steps": [],
        "source": "offline_fallback",
    }]
    return fallback


def _classify_road_width_and_type(road_name, road_ref, maneuver_type, hist):
    """Infer road width (lanes & meters) and roadway classification from OSRM road refs & history."""
    text = f"{road_name} {road_ref}".lower()
    if any(k in text for k in ("nh", "expressway", "outer ring", "orr", "highway", "ah")):
        lanes = 4
        width_m = 14.0
        width_label = "Wide Multi-Lane (14m / 4 Lanes)"
        road_type = "highway"
    elif any(k in text for k in ("sh", "state highway", "main road", "bypass", "trunk")):
        lanes = 2
        width_m = 7.5
        width_label = "Narrow Two-Lane Highway (7.5m / 2 Lanes)"
        road_type = "highway"
    elif any(k in text for k in ("street", "lane", "cross", "nagar", "colony", "market", "gate")):
        lanes = 2
        width_m = 6.0
        width_label = "Narrow Urban Turning (6.0m / 2 Lanes)"
        road_type = "urban"
    elif any(k in text for k in ("village", "feeder", "canal", "panchayat", "rural")):
        lanes = 1
        width_m = 4.5
        width_label = "Narrow Single-Lane Rural (4.5m / 1 Lane)"
        road_type = "rural"
    else:
        dom = hist.get("dominant_historical_road_type", "urban")
        road_type = dom if dom in ("highway", "urban", "rural") else "urban"
        lanes = 3 if road_type == "highway" else 2
        width_m = 10.5 if lanes >= 3 else 6.8
        width_label = f"Wide Road ({width_m}m / {lanes} Lanes)" if lanes >= 3 else f"Narrow Road ({width_m}m / {lanes} Lanes)"
    return road_type, lanes, width_m, width_label


def _classify_geometry(abs_turn, signed_turn, radius_m, maneuver_type, modifier, lanes):
    """Classify turn/curve geometry strictly from computed route bearing deltas & curve radius."""
    mtype = str(maneuver_type or "").lower()
    mod = str(modifier or "").lower()

    if "uturn" in mod or "u-turn" in mod:
        return "U-Turn", 3, 0.72
    if mtype in ("roundabout", "rotary", "fork", "merge", "on ramp", "off ramp"):
        return "Accident-Prone Junction / Merge", 2, 0.58
    if abs_turn >= 125 or (radius_m < 45 and abs_turn >= 85):
        return "Hairpin Bend", 3, 0.85
    if abs_turn >= 65 or (radius_m < 90 and abs_turn >= 45):
        if signed_turn < 0 or "left" in mod:
            return "Sharp Left Curve", 3, 0.76
        return "Sharp Right Curve", 3, 0.76
    if abs_turn >= 35 or radius_m < 180:
        if lanes <= 2:
            return "Narrow Road Turning", 2, 0.62
        return "Wide Road Turning", 1, 0.38
    if abs_turn >= 18 or radius_m < 380:
        if lanes <= 2 and radius_m < 240:
            return "Blind Curve", 2, 0.64
        return "Gradual Curve", 1, 0.25
    if mtype in ("turn", "end of road"):
        return "Dangerous Intersection", 2, 0.52
    return "Straight Corridor", 0, 0.10


def _infer_road_surface_and_lighting(weather, hist, curve_sev, road_type, hour, has_signal):
    """Derive road surface & illumination indicators from live weather + road metadata."""
    rain = float((weather or {}).get("rainfall", 0.0) or 0.0)
    cond = str((weather or {}).get("condition", "")).lower()
    vis = float((weather or {}).get("visibility", 10.0) or 10.0)
    dom_cause = str(hist.get("dominant_historical_cause", "")).lower()

    if rain >= 6.0 or "heavy rain" in cond or "storm" in cond:
        surface = "Slippery / Waterlogged"
        surf_factor = 0.82
    elif rain > 0.2 or "rain" in cond or "drizzle" in cond:
        surface = "Wet Road"
        surf_factor = 0.58
    elif dom_cause == "poor road" and road_type == "rural":
        surface = "Potholes / Uneven Surface"
        surf_factor = 0.65
    elif dom_cause == "poor road" and curve_sev >= 2:
        surface = "Damaged Road Surface"
        surf_factor = 0.55
    else:
        surface = "Dry Road"
        surf_factor = 0.10

    is_night = (int(hour) >= 19 or int(hour) <= 5)
    poor_lighting = is_night and (road_type == "rural" or not has_signal)
    fog_prone = (vis < 3.5) or ("fog" in cond) or ("mist" in cond)

    return surface, surf_factor, poor_lighting, fog_prone


def generate_location_precautions(segment):
    """
    Module 8: Generate tailored, non-generic safety recommendations
    based strictly on each segment's actual detected risk factors.
    """
    recs = []
    geom = str(segment.get("curve_classification", ""))
    lanes = int(segment.get("lanes", 2))
    surf = str(segment.get("road_surface", "Dry Road")).lower()
    vis = float(segment.get("weather_visibility_km", 10.0))
    rain = float(segment.get("weather_rainfall_mm", 0.0))
    cond = str(segment.get("weather_condition", "")).lower()
    cong = float(segment.get("congestion_pct", 30.0))
    hour = int(segment.get("analysis_hour", 12))
    poor_light = bool(segment.get("poor_lighting"))
    hist_cnt = int(segment.get("historical_accident_count", 0))

    if "narrow" in geom.lower() or (lanes <= 2 and "turning" in geom.lower()):
        recs.extend([
            "Reduce speed before entering the narrow turning.",
            "Avoid overtaking on two-lane or constricted roadway bends.",
            "Maintain adequate following distance and strict lane discipline.",
        ])
    elif any(k in geom.lower() for k in ("sharp", "hairpin", "blind", "u-turn")):
        recs.extend([
            f"Decelerate smoothly to ≤ {segment.get('safe_speed_limit_kmh', 35)} km/h prior to the {geom.lower()}.",
            "Avoid sudden steering inputs and keep both hands steady.",
            "Maintain proper vehicle control and sound horn at blind crests.",
        ])
    elif "intersection" in geom.lower() or "junction" in geom.lower():
        recs.extend([
            "Scan cross-traffic and merging vehicles from all approaches.",
            "Avoid sudden lane changes across the junction zone.",
        ])

    if rain >= 4.0 or "heavy" in cond or "storm" in cond:
        recs.extend([
            "Heavy precipitation: reduce speed and increase following gap to 4+ seconds.",
            "Avoid sudden braking to prevent hydroplaning; keep headlights active.",
        ])
    elif rain > 0.2 or "rain" in cond or "wet" in surf or "slippery" in surf:
        recs.extend([
            "Wet/slippery surface: brake early and gently before curves.",
            "Increase following distance for extended stopping distance.",
        ])

    if vis < 4.0 or "fog" in cond or "mist" in cond or segment.get("fog_prone"):
        recs.extend([
            "Low visibility / fog: switch on low-beam fog lights (avoid high-beam glare).",
            "Increase following gap and do not attempt blind overtaking.",
        ])

    if any(k in surf for k in ("pothole", "damaged", "uneven", "gravel", "muddy")):
        recs.extend([
            "Watch closely for potholes and damaged pavement patches.",
            "Maintain a steady safe speed and avoid abrupt swerves.",
        ])

    if poor_light:
        recs.append("Poor street illumination: keep headlights clean and aligned on low beam.")

    if cong >= 55.0 or hour in (17, 18, 19, 20):
        recs.extend([
            "Peak/evening traffic: watch closely for pedestrians and two-wheelers.",
            "Maintain adequate braking buffer and stay alert at junctions.",
        ])

    if hist_cnt >= 10:
        recs.append(f"Historically active corridor ({hist_cnt} recorded crashes nearby): stay inside posted safe speed.")

    if not recs:
        recs.append("Maintain defensive cruising within safe speed limits and keep a 3-second following gap.")

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for r in recs:
        if r not in seen:
            seen.add(r)
            unique.append(r)
    return unique[:6]


def build_route_segments(route, weather=None, hour=None, vehicle_type="car", traffic_cong=30.0):
    """
    Analyze road geometry along a real route polyline + OSRM step maneuvers,
    enrich with historical accident data, weather, road conditions, Hybrid GNN-Transformer
    predictions, and location-specific precautions.
    """
    engine = get_hybrid_engine()
    waypoints = route.get("waypoints") or []
    steps = route.get("steps") or []
    if len(waypoints) < 2:
        return []

    now_dt = datetime.now()
    h = int(hour if hour is not None else now_dt.hour) % 24

    # Compute cumulative distance along route polyline
    cum_km = [0.0]
    for i in range(1, len(waypoints)):
        d = haversine_km(waypoints[i - 1][0], waypoints[i - 1][1], waypoints[i][0], waypoints[i][1])
        cum_km.append(cum_km[-1] + d)
    total_km = cum_km[-1] or float(route.get("distance_km") or 1.0)

    # Collect candidate geometry & maneuver checkpoints along the route
    candidates = []
    # 1. Include significant OSRM maneuver intersections/turns
    for st in steps:
        if st.get("distance_m", 0) < 40 and st.get("maneuver_type") == "depart":
            continue
        slat, slon = st["latitude"], st["longitude"]
        # Find nearest polyline index for cumulative distance & local curvature
        best_i = 0
        best_d = 1e9
        for idx, pt in enumerate(waypoints):
            dd = (pt[0] - slat) ** 2 + (pt[1] - slon) ** 2
            if dd < best_d:
                best_d = dd
                best_i = idx
        b_before = st.get("bearing_before")
        b_after = st.get("bearing_after")
        if b_before is not None and b_after is not None:
            s_turn = _signed_turn_angle(float(b_before), float(b_after))
        elif 0 < best_i < len(waypoints) - 1:
            b1 = bearing_deg(waypoints[best_i - 1][0], waypoints[best_i - 1][1], waypoints[best_i][0], waypoints[best_i][1])
            b2 = bearing_deg(waypoints[best_i][0], waypoints[best_i][1], waypoints[best_i + 1][0], waypoints[best_i + 1][1])
            s_turn = _signed_turn_angle(b1, b2)
        else:
            s_turn = 0.0

        p_prev = waypoints[max(0, best_i - 2)]
        p_curr = waypoints[best_i]
        p_next = waypoints[min(len(waypoints) - 1, best_i + 2)]
        radius_m = _curve_radius_meters(p_prev, p_curr, p_next)

        candidates.append({
            "poly_idx": best_i,
            "route_km": cum_km[best_i],
            "latitude": slat,
            "longitude": slon,
            "road_name": st.get("road_name") or "Corridor Segment",
            "road_ref": st.get("ref") or "",
            "maneuver_type": st.get("maneuver_type") or "turn",
            "modifier": st.get("modifier") or "straight",
            "signed_turn_deg": s_turn,
            "radius_m": radius_m,
            "has_signal": st.get("intersections_count", 0) >= 2,
        })

    # 2. Scan the full polyline for sharp bends between maneuver nodes and ensure even spatial coverage
    step_stride_km = max(1.2, min(12.0, total_km / 18.0))
    last_added_km = -10.0
    for i in range(2, len(waypoints) - 2):
        b1 = bearing_deg(waypoints[i - 2][0], waypoints[i - 2][1], waypoints[i][0], waypoints[i][1])
        b2 = bearing_deg(waypoints[i][0], waypoints[i][1], waypoints[i + 2][0], waypoints[i + 2][1])
        s_turn = _signed_turn_angle(b1, b2)
        rad_m = _curve_radius_meters(waypoints[i - 2], waypoints[i], waypoints[i + 2])
        is_sharp_geom = abs(s_turn) >= 32.0 or rad_m < 140.0
        is_interval = (cum_km[i] - last_added_km) >= step_stride_km

        if is_sharp_geom or is_interval:
            # Avoid duplicating within 0.35 km of an existing candidate
            if any(abs(cum_km[i] - c["route_km"]) < 0.35 for c in candidates):
                continue
            candidates.append({
                "poly_idx": i,
                "route_km": cum_km[i],
                "latitude": waypoints[i][0],
                "longitude": waypoints[i][1],
                "road_name": f"Route Segment @ {cum_km[i]:.1f} km",
                "road_ref": "",
                "maneuver_type": "curve" if is_sharp_geom else "corridor",
                "modifier": "left" if s_turn < -15 else "right" if s_turn > 15 else "straight",
                "signed_turn_deg": s_turn,
                "radius_m": rad_m,
                "has_signal": False,
            })
            last_added_km = cum_km[i]

    # Sort along route and cap to 26 well-spaced segments so Hybrid GNN+Transformer+SHAP stays snappy
    candidates.sort(key=lambda c: c["route_km"])
    if len(candidates) > 26:
        # Keep sharpest turns + evenly spaced points
        ranked = sorted(candidates, key=lambda c: abs(c["signed_turn_deg"]), reverse=True)
        keep = set(id(c) for c in ranked[:12])
        step_pick = max(1, len(candidates) // 14)
        for idx in range(0, len(candidates), step_pick):
            keep.add(id(candidates[idx]))
        candidates = [c for c in candidates if id(c) in keep][:26]

    # Enrich every segment with real historical records, geometry classification, weather & road condition
    raw_segments = []
    veh_mult = {"2wheeler": 1.15, "heavy": 1.1, "bus": 1.08, "car": 1.0}.get(str(vehicle_type).lower(), 1.0)
    for idx, c in enumerate(candidates):
        hist = engine.query_segment_history(c["latitude"], c["longitude"], radius_km=12.0)
        road_type, lanes, width_m, width_label = _classify_road_width_and_type(
            c["road_name"], c["road_ref"], c["maneuver_type"], hist
        )
        abs_turn = abs(float(c["signed_turn_deg"]))
        curve_cls, curve_sev, geom_factor = _classify_geometry(
            abs_turn, c["signed_turn_deg"], c["radius_m"], c["maneuver_type"], c["modifier"], lanes
        )
        surface, surf_factor, poor_lighting, fog_prone = _infer_road_surface_and_lighting(
            weather, hist, curve_sev, road_type, h, c["has_signal"]
        )

        # Safe speed limit informed by geometry, lanes, and surface
        if curve_sev >= 3:
            safe_spd = 25 if lanes <= 2 else 35
        elif curve_sev == 2:
            safe_spd = 30 if lanes <= 2 else 40
        elif "wet" in surface.lower() or "slippery" in surface.lower() or "pothole" in surface.lower():
            safe_spd = 35
        elif road_type == "highway":
            safe_spd = 60
        else:
            safe_spd = 45

        # Time-based pattern insight for THIS specific segment's historical hourly data
        peak_h = hist["peak_accident_hour"]
        hourly_arr = hist["hourly_counts"]
        current_h_cnt = hourly_arr[h] if len(hourly_arr) == 24 else 0
        is_local_peak_window = hist["local_records_found"] and (abs(h - peak_h) <= 1 or current_h_cnt >= max(1, hist["peak_hour_count"] * 0.75))
        time_pattern_text = (
            f"Peak historical accidents around {peak_h:02d}:00 ({hist['peak_hour_count']} cases in 12km)"
            if hist["local_records_found"]
            else f"No direct historical crash records in 12km (nearest record {hist['nearest_historical_record_km']} km away)"
        )

        seg_name = c["road_name"]
        if seg_name.startswith("Route Segment") or seg_name == "Corridor Segment":
            seg_name = f"{curve_cls} ({c['route_km']:.1f} km)"
        elif curve_cls != "Straight Corridor" and curve_cls.lower() not in seg_name.lower():
            seg_name = f"{seg_name} — {curve_cls}"

        seg_dict = {
            "segment_id": f"SEG-{route['route_index']}-{idx+1}",
            "segment_index": idx,
            "name": seg_name,
            "road_name": c["road_name"],
            "road_ref": c["road_ref"],
            "latitude": round(c["latitude"], 6),
            "longitude": round(c["longitude"], 6),
            "route_km": round(c["route_km"], 2),
            "distance_from_vehicle_km": round(c["route_km"], 2),
            "road_type": road_type,
            "lanes": lanes,
            "road_width_m": width_m,
            "road_width_label": width_label,
            "turning_angle_deg": round(abs_turn, 1),
            "turn_direction": "Left" if c["signed_turn_deg"] < -12 else "Right" if c["signed_turn_deg"] > 12 else "Straight",
            "curve_radius_m": round(c["radius_m"], 0),
            "curve_classification": curve_cls,
            "curve_severity": curve_sev,
            "geometry_risk_factor": round(geom_factor * veh_mult, 3),
            "road_surface": surface,
            "surface_risk_factor": surf_factor,
            "poor_lighting": poor_lighting,
            "fog_prone": fog_prone,
            "has_signal": c["has_signal"],
            "congestion_pct": round(float(traffic_cong), 1),
            "speed_kmh": safe_spd + (12 if curve_sev >= 2 else 0),
            "safe_speed_limit_kmh": safe_spd,
            "vehicle_type": vehicle_type,
            "time_pattern_summary": time_pattern_text,
            "is_local_peak_window": is_local_peak_window,
            **hist,
        }
        raw_segments.append(seg_dict)

    # Run actual Hybrid GNN + Transformer + XGBoost model on all route segments
    predicted = engine.predict_segments(raw_segments, weather=weather, hour=h, dt=now_dt)
    for seg in predicted:
        seg["precautions"] = generate_location_precautions(seg)

    return predicted


def monitor_journey_progress(
    segments,
    waypoints,
    veh_lat,
    veh_lon,
    veh_speed_kmh=45.0,
    alert_config=None,
    deviation_threshold_km=0.38,
):
    """
    Module 2, 3 & 9: Track live vehicle position along route, calculate route progress
    and deviation, sort upcoming hazards by distance from vehicle, and emit distance-based alerts.
    """
    alert_config = alert_config or {}
    d_ahead_km = float(alert_config.get("ahead_km", 4.0))
    d_warn2_km = float(alert_config.get("warn_2km", 2.0))
    d_warn1_km = float(alert_config.get("warn_1km", 1.0))
    d_imm_km = float(alert_config.get("immediate_km", 0.45))

    # 1. Measure deviation from route polyline & nearest point along route
    min_dev_km = 999.0
    nearest_poly_idx = 0
    if waypoints and len(waypoints) >= 2:
        cum_km = [0.0]
        for i in range(1, len(waypoints)):
            cum_km.append(cum_km[-1] + haversine_km(waypoints[i - 1][0], waypoints[i - 1][1], waypoints[i][0], waypoints[i][1]))
        total_route_km = max(0.01, cum_km[-1])
        best_route_km = 0.0
        for i in range(len(waypoints) - 1):
            d_km, t = _point_to_segment_distance_km(
                veh_lat, veh_lon,
                waypoints[i][0], waypoints[i][1],
                waypoints[i + 1][0], waypoints[i + 1][1],
            )
            if d_km < min_dev_km:
                min_dev_km = d_km
                nearest_poly_idx = i
                seg_len = cum_km[i + 1] - cum_km[i]
                best_route_km = cum_km[i] + t * seg_len
        progress_pct = round(min(100.0, max(0.0, (best_route_km / total_route_km) * 100.0)), 1)
    else:
        best_route_km = 0.0
        total_route_km = 1.0
        progress_pct = 0.0

    deviated = min_dev_km > deviation_threshold_km

    # 2. Compute live distance from vehicle to every segment and filter upcoming ones
    upcoming = []
    all_with_dist = []
    for seg in (segments or []):
        d_direct = haversine_km(veh_lat, veh_lon, seg["latitude"], seg["longitude"])
        d_along = float(seg.get("route_km", 0.0)) - best_route_km
        is_ahead = (d_along >= -0.15) or (d_direct <= 0.35)
        item = dict(seg)
        item["distance_from_vehicle_km"] = round(d_direct, 2)
        item["distance_along_route_km"] = round(max(0.0, d_along), 2)
        item["is_ahead"] = is_ahead
        all_with_dist.append(item)
        if is_ahead:
            upcoming.append(item)

    upcoming.sort(key=lambda x: x["distance_from_vehicle_km"])
    if not upcoming and all_with_dist:
        all_with_dist.sort(key=lambda x: x["distance_from_vehicle_km"])
        upcoming = all_with_dist[:5]

    # 3. Generate distance-based alert for nearest significant hazard
    alerts = []
    for h_seg in upcoming:
        tier = h_seg.get("risk_tier", "LOW")
        dist_km = h_seg["distance_from_vehicle_km"]
        if tier == "LOW" and h_seg.get("curve_severity", 0) < 2:
            continue
        if dist_km <= d_imm_km:
            category = "Immediate caution zone"
            severity = "CRITICAL"
        elif dist_km <= d_warn1_km:
            category = f"Upcoming hazard within {d_warn1_km:g} km"
            severity = "HIGH"
        elif dist_km <= d_warn2_km:
            category = f"Upcoming hazard within {d_warn2_km:g} km"
            severity = "MODERATE"
        elif dist_km <= d_ahead_km:
            category = "Hazard detected ahead"
            severity = "INFO"
        else:
            continue

        factors = [
            h_seg.get("curve_classification"),
            h_seg.get("road_surface"),
            f"Vis {h_seg.get('weather_visibility_km', 10)} km" if h_seg.get("weather_visibility_km", 10) < 5 else None,
            f"Peak Hour ({h_seg.get('analysis_hour', 12):02d}:00)" if h_seg.get("is_local_peak_window") else None,
        ]
        alerts.append({
            "segment_id": h_seg["segment_id"],
            "category": category,
            "severity": severity,
            "hazard_name": h_seg["name"],
            "distance_km": dist_km,
            "distance_m": int(round(dist_km * 1000)),
            "risk_classification": h_seg["risk_classification"],
            "risk_score": h_seg["predicted_risk_score"],
            "contributing_factors": [f for f in factors if f],
            "recommended_precaution": (h_seg.get("precautions") or ["Reduce speed and maintain safe gap."])[0],
        })

    nearest_hazard = upcoming[0] if upcoming else None
    current_eta_min = round(((total_route_km - best_route_km) / max(15.0, float(veh_speed_kmh or 45.0))) * 60.0, 1)

    return {
        "route_progress_pct": progress_pct,
        "covered_km": round(best_route_km, 2),
        "remaining_km": round(max(0.0, total_route_km - best_route_km), 2),
        "eta_remaining_min": max(0.0, current_eta_min),
        "deviation_km": round(min_dev_km, 3),
        "route_deviated": deviated,
        "nearest_poly_idx": nearest_poly_idx,
        "nearest_hazard": nearest_hazard,
        "upcoming_hazards": upcoming,
        "active_alerts": alerts[:5],
    }


def compile_journey_summary(payload):
    """Module 14: Build structured Journey Summary Report from journey telemetry & XAI."""
    origin = payload.get("origin_label") or "Origin"
    destination = payload.get("destination_label") or "Destination"
    total_distance_km = float(payload.get("total_distance_km") or 0.0)
    duration_min = float(payload.get("duration_min") or 0.0)
    segments = payload.get("segments") or []
    history_log = payload.get("prediction_history") or []
    shap_highlights = payload.get("shap_highlights") or []
    lime_highlights = payload.get("lime_highlights") or []

    critical_segs = [s for s in segments if s.get("risk_tier") == "CRITICAL"]
    high_segs = [s for s in segments if s.get("risk_tier") == "HIGH"]
    mod_segs = [s for s in segments if s.get("risk_tier") == "MODERATE"]

    hazard_types = sorted({
        str(s.get("curve_classification"))
        for s in segments
        if s.get("curve_classification") and s.get("curve_classification") != "Straight Corridor"
    })
    weather_list = sorted({
        f"{s.get('weather_condition')} ({s.get('weather_temp_c')}°C, Vis {s.get('weather_visibility_km')} km)"
        for s in segments
        if s.get("weather_condition")
    })

    precautions = []
    seen_p = set()
    for s in sorted(segments, key=lambda x: x.get("predicted_risk_score", 0), reverse=True)[:5]:
        for p in s.get("precautions") or []:
            if p not in seen_p:
                seen_p.add(p)
                precautions.append(p)

    # Generate real SHAP + LIME summary on the highest-risk segment if not already provided
    engine = get_hybrid_engine()
    if not shap_highlights and segments:
        top_seg = max(segments, key=lambda x: x.get("predicted_risk_score", 0))
        sh = engine.explain_segment_shap(top_seg)
        shap_highlights = [{
            "segment": top_seg["name"],
            "risk": top_seg["risk_classification"],
            "narrative": sh["narrative"],
            "top_factors": sh["contributions"][:4],
        }]
    if not lime_highlights and segments:
        top_seg = max(segments, key=lambda x: x.get("predicted_risk_score", 0))
        lm = engine.explain_segment_lime(top_seg)
        lime_highlights = [{
            "segment": top_seg["name"],
            "fidelity_r2": lm["local_fidelity_r2"],
            "top_weights": lm["items"][:5],
        }]

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "origin": origin,
        "destination": destination,
        "total_distance_km": round(total_distance_km, 2),
        "travel_duration_min": round(duration_min, 1),
        "critical_risk_count": len(critical_segs),
        "high_risk_count": len(high_segs) + len(critical_segs),
        "moderate_risk_count": len(mod_segs),
        "total_segments_analyzed": len(segments),
        "hazard_types_detected": hazard_types,
        "weather_conditions_encountered": weather_list,
        "prediction_history": history_log[-25:],
        "recommended_precautions": precautions[:8],
        "shap_explanations": shap_highlights,
        "lime_explanations": lime_highlights,
    }
