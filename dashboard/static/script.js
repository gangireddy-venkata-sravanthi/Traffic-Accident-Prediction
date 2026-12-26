/* ============================================================
   ROADSAFE AI 2.0 ULTRA — CLIENT INTERACTION ENGINE
   ============================================================ */

let mainMap, routeMap, hotspotMap;
let userMarker, accuracyCircle, mainHotspotLayer, mainHeatLayer;
let routeLayers = [];
let hotspotClusterLayer, hotspotHeatLayer;
let trendChart, simRadarChart, causeChart, cityChart, severityChart, roadTypeChart;

// Dynamic Traveling Radar & Map Layers
let radarBeamsEnabled = true;
let threatRingsEnabled = true;
let radarBeamLayers = [];
let threatRingLayers = [];
let lastSpokenSpotId = null;
let lastSpeechTime = 0;

// Default start location: Vadlamudi / Vignan University on SH-261
let currentGPS = {
  latitude: 16.2340,
  longitude: 80.5530,
  accuracy: 12,
  speed: 12.5,
  heading: 75,
  city: "Vadlamudi (SH-261)"
};
let voiceAlertEnabled = true;
let bilingualMode = true;
let lastRiskAlertLevel = "LOW";
let routesData = [];
let allHotspots = [];
let selectedCity = "Bangalore";
let gpsWatchId = null;
let gpsFixReceived = false;
let gpsStatusLabel = "Manual Location";
let isLocatingTopGps = false;
let isLocatingJourneyGps = false;
const GEO_OPTIONS = {
  enableHighAccuracy: false,
  timeout: 20000,
  maximumAge: 300000
};
let isMapDark = true;
let isSimulatingDrive = false;
let driveInterval = null;
let driveStep = 0;
let xaiSourceMode = "live";
let lastLiveXAI = null;
let lastSimXAI = null;

// High-definition road corridor waypoints for realistic dynamic travel simulation along SH-261
const SH261_CORRIDOR_WAYPOINTS = [
  { lat: 16.2735, lon: 80.4900, speed: 52, heading: 115, name: "Vejendla Rural Cross" },
  { lat: 16.2650, lon: 80.5050, speed: 38, heading: 120, name: "Vejendla Railway Crossing" },
  { lat: 16.2550, lon: 80.5220, speed: 55, heading: 125, name: "Suddapalli Highway Straight" },
  { lat: 16.2420, lon: 80.5410, speed: 48, heading: 120, name: "Gowdapalem Approach" },
  { lat: 16.2340, lon: 80.5530, speed: 32, heading: 110, name: "Vignan University / Vadlamudi Cross" },
  { lat: 16.2290, lon: 80.5650, speed: 42, heading: 105, name: "Vadlamudi Market Junction" },
  { lat: 16.2240, lon: 80.5820, speed: 35, heading: 95, name: "Tenali Road Canal Bridge" },
  { lat: 16.2205, lon: 80.6050, speed: 30, heading: 85, name: "Sangam Jagarlamudi S-Curve" },
  { lat: 16.2280, lon: 80.6280, speed: 50, heading: 70, name: "Angalakuduru Approach" },
  { lat: 16.2400, lon: 80.6450, speed: 45, heading: 60, name: "Tenali Town Bypass Entrance" }
];

const CITY_COORDINATES = {
  "Vadlamudi": [16.2340, 80.5530],
  "Guntur": [16.3067, 80.4365],
  "Bangalore": [12.9716, 77.5946],
  "Hyderabad": [17.3850, 78.4867],
  "Mumbai": [19.0760, 72.8777],
  "Pune": [18.5204, 73.8567],
  "Delhi": [28.6139, 77.2090],
  "Chennai": [13.0827, 80.2707],
  "Kolkata": [22.5726, 88.3639],
  "Chandigarh": [30.7333, 76.7794]
};

const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>'"]/g, c => ({
  "&":"&amp;","<":"&lt;",">":"&gt;","'":"&#39;",'"':"&quot;"
}[c]));

function getCSRFToken() {
  const meta = document.querySelector('meta[name="csrf-token"]');
  if (meta && meta.content) return meta.content;
  const match = document.cookie.match(/(?:^|;\s*)roadsafe_csrf=([^;]+)/);
  return match ? decodeURIComponent(match[1]) : "";
}

function handleAuthRedirect(res) {
  if (res && res.status === 401) {
    window.location.href = "/login?next=/dashboard";
    return true;
  }
  return false;
}

function showToast(message, type = "info", durationMs = 4200) {
  let container = $("toastContainer");
  if (!container) {
    container = document.createElement("div");
    container.id = "toastContainer";
    container.className = "toast-container";
    container.setAttribute("aria-live", "polite");
    document.body.appendChild(container);
  }
  const toast = document.createElement("div");
  toast.className = `toast-item toast-${type}`;
  const icon = type === "error" ? "⚠️" : type === "success" ? "✅" : type === "warning" ? "⚡" : "ℹ️";
  toast.innerHTML = `
    <span>${icon} ${esc(message)}</span>
    <button type="button" class="toast-close" aria-label="Dismiss notification">&times;</button>
  `;
  const remove = () => {
    if (toast.parentNode) toast.parentNode.removeChild(toast);
  };
  toast.querySelector(".toast-close").addEventListener("click", remove);
  container.appendChild(toast);
  if (durationMs > 0) {
    setTimeout(remove, durationMs);
  }
}

function setGpsStatusState(state) {
  gpsStatusLabel = state;
  const vehBadge = $("vehicleGpsBadge");
  if (vehBadge) {
    vehBadge.textContent = state === "GPS Live" ? "GPS Live" : state;
  }
  const topBtn = $("gpsBtn");
  if (topBtn && !isLocatingTopGps) {
    if (state === "GPS Live") {
      topBtn.textContent = "📍 GPS Live";
      topBtn.classList.add("active");
    } else if (state === "GPS Unavailable") {
      topBtn.textContent = "📍 GPS Unavailable";
      topBtn.classList.remove("active");
    } else if (state === "Approximate") {
      topBtn.textContent = "🌐 Approximate";
      topBtn.classList.remove("active");
    } else {
      topBtn.textContent = "📍 Enable GPS";
      topBtn.classList.remove("active");
    }
  }
  if (!journeyState.isSimulated) {
    const jBadge = $("journeyTelemetryBadge");
    const jSrc = $("jGpsSourceTag");
    if (jBadge) {
      jBadge.classList.remove("live-gps", "sim-demo", "gps-unavailable", "gps-approx");
      if (state === "GPS Live") {
        jBadge.textContent = "📡 GPS Live";
        jBadge.classList.add("live-gps");
      } else if (state === "GPS Unavailable") {
        jBadge.textContent = "⚠️ GPS Unavailable";
        jBadge.classList.add("gps-unavailable");
      } else if (state === "Approximate") {
        jBadge.textContent = "🌐 Approximate";
        jBadge.classList.add("gps-approx");
      } else {
        jBadge.textContent = "📍 Manual Location";
      }
    }
    if (jSrc) jSrc.textContent = state;
  }
}

async function tryIpApproximateLocation() {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 3500);
  try {
    const res = await fetch("https://ipapi.co/json/", { signal: controller.signal });
    if (!res.ok) return null;
    const data = await res.json();
    const lat = Number(data.latitude);
    const lon = Number(data.longitude);
    if (Number.isFinite(lat) && Number.isFinite(lon)) {
      return {
        latitude: lat,
        longitude: lon,
        city: data.city || "Approximate",
        label: "Approximate"
      };
    }
  } catch (e) {
    return null;
  } finally {
    clearTimeout(timer);
  }
  return null;
}

// ============================================================
// MAPS INITIALIZATION (100% Free OpenStreetMap - No API Key)
// ============================================================
const osmTileUrl = "https://tile.openstreetmap.org/{z}/{x}/{y}.png";
const tileOptions = {
  maxZoom: 19,
  attribution: "&copy; <a href='https://www.openstreetmap.org/copyright'>OpenStreetMap</a> contributors"
};

function initMaps() {
  // 1. Main Live Command Map
  const mapEl = $("map");
  mapEl.classList.add("map-dark-theme");
  mainMap = L.map("map", { zoomControl: true }).setView([16.2340, 80.5530], 13);
  L.tileLayer(osmTileUrl, tileOptions).addTo(mainMap);
  mainHotspotLayer = L.layerGroup().addTo(mainMap);

  // 2. Safer Route Map
  const routeEl = $("routeMap");
  routeEl.classList.add("map-dark-theme");
  routeMap = L.map("routeMap", { zoomControl: true }).setView([16.2340, 80.5530], 11);
  L.tileLayer(osmTileUrl, tileOptions).addTo(routeMap);

  // 3. Hotspots Dedicated Map
  const hotEl = $("hotspotMap");
  hotEl.classList.add("map-dark-theme");
  hotspotMap = L.map("hotspotMap", { zoomControl: true }).setView([16.2340, 80.5530], 12);
  L.tileLayer(osmTileUrl, tileOptions).addTo(hotspotMap);
  hotspotClusterLayer = L.layerGroup().addTo(hotspotMap);

  // 4. Live Journey Risk Map
  if ($("journeyMap")) {
    $("journeyMap").classList.add("map-dark-theme");
    window.journeyMap = L.map("journeyMap", { zoomControl: true }).setView([12.9716, 77.5946], 9);
    L.tileLayer(osmTileUrl, tileOptions).addTo(window.journeyMap);
    window.journeyLayerGroup = L.layerGroup().addTo(window.journeyMap);
  }
}

function riskColor(risk) {
  const r = String(risk || "").toUpperCase();
  return r === "CRITICAL" ? "#ff0055" : r === "HIGH" ? "#ef4444" : r === "MEDIUM" || r === "MODERATE" ? "#f59e0b" : "#10b981";
}

function createPinIcon(risk, isUser = false) {
  if (isUser) {
    return L.divIcon({
      className: "user-live-pin",
      html: `
        <div class="user-pulse-wrap">
          <div class="user-pulse-ring"></div>
          <div class="user-core-pin">🚗</div>
        </div>
      `,
      iconSize: [44, 44],
      iconAnchor: [22, 22]
    });
  }

  const color = riskColor(risk);
  const size = 14;
  return L.divIcon({
    className: "",
    html: `<div style="
      width: ${size}px; height: ${size}px;
      border-radius: 50%;
      background: ${color};
      border: 2px solid #ffffff;
      box-shadow: 0 0 14px ${color}, 0 0 0 3px ${color}33;
    "></div>`,
    iconSize: [size, size],
    iconAnchor: [size / 2, size / 2]
  });
}

function createBlackspotIcon(risk, score) {
  const color = riskColor(risk);
  const haloColor = (risk === "CRITICAL") ? "rgba(255, 0, 85, 0.45)" :
                    (risk === "HIGH") ? "rgba(239, 68, 68, 0.35)" : "rgba(245, 158, 11, 0.3)";
  return L.divIcon({
    className: "blackspot-pulse-pin",
    html: `
      <div class="blackspot-halo" style="background: ${haloColor}; border: 1.5px solid ${color};"></div>
      <div class="blackspot-core" style="background: ${color};">⚠️</div>
    `,
    iconSize: [32, 32],
    iconAnchor: [16, 16]
  });
}

function toggleMapStyle() {
  isMapDark = !isMapDark;
  const elements = [$("map"), $("routeMap"), $("hotspotMap")];
  elements.forEach(el => {
    if (!el) return;
    if (isMapDark) {
      el.classList.add("map-dark-theme");
      el.classList.remove("map-street-theme");
    } else {
      el.classList.remove("map-dark-theme");
      el.classList.add("map-street-theme");
    }
  });
  $("toggleMapStyleBtn").textContent = isMapDark ? "🌓 Map: Dark" : "🗺️ Map: Street";
}

// ============================================================
// SIMULATED LIVE DRIVING ALONG CORRIDOR
// ============================================================
function toggleSimulatedDrive() {
  isSimulatingDrive = !isSimulatingDrive;
  const btn = $("simDriveBtn");
  if (!btn) return;

  if (isSimulatingDrive) {
    btn.textContent = "⏹️ Stop Driving";
    btn.classList.add("active");
    speakAlert("Live simulated vehicle navigation started on SH-261 corridor.");

    let wpIdx = 0;
    let subProgress = 0;

    driveInterval = setInterval(async () => {
      subProgress += 0.22;
      if (subProgress >= 1.0) {
        subProgress = 0;
        wpIdx = (wpIdx + 1) % (SH261_CORRIDOR_WAYPOINTS.length - 1);
      }

      const p1 = SH261_CORRIDOR_WAYPOINTS[wpIdx];
      const p2 = SH261_CORRIDOR_WAYPOINTS[wpIdx + 1];

      const lat = p1.lat + (p2.lat - p1.lat) * subProgress;
      const lon = p1.lon + (p2.lon - p1.lon) * subProgress;
      const speedKmh = Math.round(p1.speed + (p2.speed - p1.speed) * subProgress);
      const heading = p1.heading || 85;

      currentGPS.latitude = lat;
      currentGPS.longitude = lon;
      currentGPS.speed = speedKmh / 3.6;
      currentGPS.heading = heading;

      updateGPSUI(currentGPS);

      if (userMarker) {
        userMarker.setLatLng([lat, lon]);
      }
      if (accuracyCircle) {
        accuracyCircle.setLatLng([lat, lon]);
      }
      if (mainMap && !mainMap._userMoved) {
        mainMap.panTo([lat, lon]);
      }

      // Re-render radar beams and threat buffer circles around the new vehicle coordinates
      renderThreatRings([lat, lon]);
      renderRadarBeams([lat, lon], allHotspots);

      // Periodically refresh dashboard data to recalculate live hazard proximities
      refreshDashboard();

      try {
        await fetch("/api/location", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRF-Token": getCSRFToken()
          },
          body: JSON.stringify({
            latitude: lat,
            longitude: lon,
            speed: currentGPS.speed,
            heading: currentGPS.heading,
            accuracy: 12
          })
        });
      } catch (e) {}

    }, 1100);

  } else {
    clearInterval(driveInterval);
    btn.textContent = "🚗 Live Drive Sim";
    btn.classList.remove("active");
    speakAlert("Simulated driving paused.");
  }
}

// ============================================================
// AUDIO VOICE SYNTHESIS, BILINGUAL (EN + TE) & SIREN
// ============================================================
const TE_RISK_MAP = {
  "Low Risk": "తక్కువ ప్రమాదం",
  "Moderate Risk": "మధ్యస్థ ప్రమాదం",
  "High Risk": "అధిక ప్రమాదం",
  "Critical Risk": "అత్యవసర ప్రమాదం",
  "LOW": "తక్కువ ప్రమాదం",
  "MODERATE": "మధ్యస్థ ప్రమాదం",
  "HIGH": "అధిక ప్రమాదం",
  "CRITICAL": "అత్యవసర ప్రమాదం",
};

const TE_UI_STRINGS = {
  en: {
    mapTitle: "Interactive Route Risk Map",
    mapSub: "Click any segment marker to inspect SHAP/LIME reasons and precautions",
    segTitle: "Route Segments",
    segSub: "Sorted by distance from vehicle",
  },
  te: {
    mapTitle: "Interactive Route Risk Map (రూట్ రిస్క్ మ్యాప్)",
    mapSub: "Click any segment marker to inspect SHAP/LIME reasons and precautions • మార్కర్ పై క్లిక్ చేయండి",
    segTitle: "Route Segments (మార్గ విభాగాలు)",
    segSub: "Sorted by distance from vehicle • వాహనం నుండి దూరం క్రమంలో",
  },
};

function applyLanguageMode() {
  const btn = $("langToggleBtn");
  if (btn) {
    btn.classList.toggle("active", bilingualMode);
    btn.innerHTML = bilingualMode
      ? `<span class="lang-stack"><b>EN</b><small>+ TE</small></span>`
      : `<span class="lang-stack"><b>EN</b><small>ONLY</small></span>`;
  }
  const dict = bilingualMode ? TE_UI_STRINGS.te : TE_UI_STRINGS.en;
  if ($("jMapCardTitle")) $("jMapCardTitle").textContent = dict.mapTitle;
  if ($("jMapCardSub")) $("jMapCardSub").textContent = dict.mapSub;
  if ($("jSegCardTitle")) $("jSegCardTitle").textContent = dict.segTitle;
  if ($("jSegCardSub")) $("jSegCardSub").textContent = dict.segSub;

  if (journeyState.selectedSegmentId && journeyState.segments.length) {
    const activeSeg = journeyState.segments.find(s => s.segment_id === journeyState.selectedSegmentId);
    if (activeSeg) renderSegmentPrecautions(activeSeg);
  }
}

function speakAlert(text, teText = "") {
  if (!voiceAlertEnabled || !('speechSynthesis' in window)) return;
  try {
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = "en-IN";
    utterance.rate = 1.05;
    utterance.pitch = 1.0;
    utterance.volume = 0.9;
    window.speechSynthesis.speak(utterance);

    if (bilingualMode && teText) {
      const teUtt = new SpeechSynthesisUtterance(teText);
      teUtt.lang = "te-IN";
      teUtt.rate = 1.0;
      teUtt.volume = 0.9;
      window.speechSynthesis.speak(teUtt);
    }
  } catch (e) {
    console.warn("Speech synthesis error:", e);
  }
}

function toggleAudio() {
  voiceAlertEnabled = !voiceAlertEnabled;
  $("audioIcon").textContent = voiceAlertEnabled ? "🔊" : "🔇";
  $("audioLabel").textContent = voiceAlertEnabled ? "Voice: ON" : "Voice: OFF";
  $("audioToggleBtn").classList.toggle("active", voiceAlertEnabled);
  $("hudAudioState").textContent = voiceAlertEnabled ? "ACTIVE" : "MUTED";
  if (voiceAlertEnabled) {
    speakAlert("Voice road safety notifications activated.", "వాయిస్ రోడ్ సేఫ్టీ హెచ్చరికలు ప్రారంభించబడ్డాయి.");
  }
}

// ============================================================
// CHARTS INITIALIZATION
// ============================================================
function initCharts() {
  const common = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: { legend: { display: false } }
  };

  // 1. 24-Hour Trend Chart
  const ctxTrend = $("trendChart");
  trendChart = new Chart(ctxTrend, {
    type: "line",
    data: {
      labels: ["00:00","02:00","04:00","06:00","08:00 (Peak)","10:00","12:00","14:00","16:00","18:00 (Peak)","20:00","22:00"],
      datasets: [{
        label: "Accident Risk Index %",
        data: [35.6, 34.1, 35.5, 39.0, 60.8, 61.0, 39.8, 39.4, 38.0, 61.3, 39.1, 38.3],
        borderColor: "#00f2fe",
        backgroundColor: "rgba(0, 242, 254, 0.12)",
        fill: true,
        tension: 0.38,
        borderWidth: 2.5,
        pointBackgroundColor: function(ctx) {
          const val = ctx.raw;
          return val >= 60 ? "#ef4444" : "#00f2fe";
        },
        pointRadius: 4,
        pointHoverRadius: 6
      }]
    },
    options: {
      ...common,
      scales: {
        x: { ticks: { color: "#849bbb", font: { size: 9 } }, grid: { display: false } },
        y: { min: 20, max: 80, ticks: { color: "#849bbb", callback: v => v + "%" }, grid: { color: "rgba(255,255,255,0.05)" } }
      }
    }
  });

  // 2. What-If Simulator Radar Chart
  const ctxRadar = $("simRadarChart");
  simRadarChart = new Chart(ctxRadar, {
    type: "radar",
    data: {
      labels: ["Speed", "Weather", "Low Visibility", "Traffic", "Surface", "Fatigue / Time"],
      datasets: [{
        label: "Simulated Hazard Contribution",
        data: [85, 60, 70, 75, 65, 75],
        backgroundColor: "rgba(239, 68, 68, 0.25)",
        borderColor: "#ef4444",
        borderWidth: 2,
        pointBackgroundColor: "#ff0055",
        pointRadius: 4
      }]
    },
    options: {
      ...common,
      scales: {
        r: {
          min: 0,
          max: 100,
          ticks: { display: false, stepSize: 25 },
          grid: { color: "rgba(255, 255, 255, 0.08)" },
          angleLines: { color: "rgba(255, 255, 255, 0.1)" },
          pointLabels: { color: "#cbd5e1", font: { size: 10, weight: "bold" } }
        }
      }
    }
  });

  // 3. Analytics Charts
  initMacroAnalyticsCharts();
}

function initMacroAnalyticsCharts() {
  const fontColor = "#94a3b8";

  // Cause Donut
  causeChart = new Chart($("causeChart"), {
    type: "doughnut",
    data: {
      labels: ["Distraction", "Overspeeding", "Weather", "Drunk Driving", "Poor Road"],
      datasets: [{
        data: [4026, 4025, 3997, 3978, 3974],
        backgroundColor: ["#f59e0b", "#ef4444", "#06b6d4", "#ec4899", "#8b5cf6"],
        borderWidth: 2,
        borderColor: "#091322"
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: {
        legend: { position: "right", labels: { color: fontColor, font: { size: 9 }, boxWidth: 12 } }
      }
    }
  });

  // City Comparison Bar
  cityChart = new Chart($("cityChart"), {
    type: "bar",
    data: {
      labels: ["Bangalore", "Mumbai", "Delhi", "Pune", "Chennai", "Hyderabad", "Kolkata", "Chandigarh"],
      datasets: [{
        label: "Accidents",
        data: [2438, 2492, 2433, 2517, 2575, 2409, 2559, 2577],
        backgroundColor: "#00f2fe",
        borderRadius: 5
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: fontColor, font: { size: 8 } }, grid: { display: false } },
        y: { ticks: { color: fontColor }, grid: { color: "rgba(255,255,255,0.05)" } }
      }
    }
  });

  // Severity Donut
  severityChart = new Chart($("severityChart"), {
    type: "pie",
    data: {
      labels: ["Minor (48.2%)", "Major (32.6%)", "Fatal (19.2%)"],
      datasets: [{
        data: [48.2, 32.6, 19.2],
        backgroundColor: ["#10b981", "#f59e0b", "#ef4444"],
        borderColor: "#091322"
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { position: "right", labels: { color: fontColor, font: { size: 9 }, boxWidth: 12 } } }
    }
  });

  // Road Type Bar
  roadTypeChart = new Chart($("roadTypeChart"), {
    type: "bar",
    data: {
      labels: ["National / State Highway", "Urban City Arterials"],
      datasets: [{
        label: "% Share",
        data: [54, 46],
        backgroundColor: ["#3b82f6", "#8b5cf6"],
        borderRadius: 6
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: fontColor }, grid: { display: false } },
        y: { max: 100, ticks: { color: fontColor, callback: v => v + "%" }, grid: { color: "rgba(255,255,255,0.05)" } }
      }
    }
  });
}

// ============================================================
// SIMULATOR LOGIC
// ============================================================
let simDebounceTimer = null;

function setupSimulator() {
  const inputs = ["simSpeed", "simWeather", "simVis", "simCong", "simSurface", "simHour", "simRoadType", "simVeh"];
  inputs.forEach(id => {
    const el = $(id);
    if (!el) return;
    el.addEventListener("input", () => {
      updateSimulatorLabels();
      clearTimeout(simDebounceTimer);
      simDebounceTimer = setTimeout(runSimulation, 150);
    });
  });

  // Scenario Presets
  document.querySelectorAll(".preset-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      applyPreset(btn.dataset.preset);
    });
  });
}

function updateSimulatorLabels() {
  const speed = $("simSpeed").value;
  const weather = $("simWeather").value;
  const vis = $("simVis").value;
  const cong = $("simCong").value;
  const surface = $("simSurface").value;
  const hour = parseInt($("simHour").value);

  $("simSpeedVal").textContent = `${speed} km/h`;
  $("simWeatherVal").textContent = $("simWeather").options[$("simWeather").selectedIndex].text;
  $("simVisVal").textContent = `${vis} km`;
  $("simCongVal").textContent = `${cong}%`;
  $("simSurfaceVal").textContent = $("simSurface").options[$("simSurface").selectedIndex].text;

  const timePeriod = (hour >= 8 && hour <= 10) ? "(Morning Peak)" : (hour >= 17 && hour <= 20) ? "(Evening Peak)" : (hour >= 0 && hour <= 4) ? "(Late Night Fatigue)" : "(Off-Peak)";
  $("simHourVal").textContent = `${String(hour).padStart(2, "0")}:00 hrs ${timePeriod}`;
  $("simRoadTypeVal").textContent = $("simRoadType").options[$("simRoadType").selectedIndex].text;
  $("simVehVal").textContent = $("simVeh").options[$("simVeh").selectedIndex].text;
}

function applyPreset(preset) {
  if (preset === "monsoon") {
    $("simSpeed").value = 85;
    $("simWeather").value = "heavy_rain";
    $("simVis").value = 1.5;
    $("simCong").value = 65;
    $("simSurface").value = "wet";
    $("simHour").value = 21;
    $("simRoadType").value = "highway";
    $("simVeh").value = "car";
  } else if (preset === "rush") {
    $("simSpeed").value = 55;
    $("simWeather").value = "clear";
    $("simVis").value = 6.0;
    $("simCong").value = 95;
    $("simSurface").value = "dry";
    $("simHour").value = 18;
    $("simRoadType").value = "urban";
    $("simVeh").value = "car";
  } else if (preset === "fog") {
    $("simSpeed").value = 75;
    $("simWeather").value = "fog";
    $("simVis").value = 0.8;
    $("simCong").value = 40;
    $("simSurface").value = "slippery";
    $("simHour").value = 5;
    $("simRoadType").value = "expressway";
    $("simVeh").value = "car";
  } else if (preset === "clear") {
    $("simSpeed").value = 60;
    $("simWeather").value = "clear";
    $("simVis").value = 12.0;
    $("simCong").value = 20;
    $("simSurface").value = "dry";
    $("simHour").value = 11;
    $("simRoadType").value = "highway";
    $("simVeh").value = "car";
  } else if (preset === "night") {
    $("simSpeed").value = 100;
    $("simWeather").value = "clear";
    $("simVis").value = 4.0;
    $("simCong").value = 15;
    $("simSurface").value = "dry";
    $("simHour").value = 2;
    $("simRoadType").value = "highway";
    $("simVeh").value = "heavy";
  }
  updateSimulatorLabels();
  runSimulation();
}

async function runSimulation() {
  const payload = {
    speed: $("simSpeed").value,
    weather: $("simWeather").value,
    visibility: $("simVis").value,
    congestion: $("simCong").value,
    road_surface: $("simSurface").value,
    hour: $("simHour").value,
    road_type: $("simRoadType").value,
    vehicle_type: $("simVeh").value
  };

  try {
    const res = await fetch("/api/simulate", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-CSRF-Token": getCSRFToken()
      },
      body: JSON.stringify(payload)
    });
    if (handleAuthRedirect(res)) return;
    if (!res.ok) throw new Error(res.status);
    const data = await res.json();

    // Update UI
    $("simScore").textContent = `${data.score.toFixed(1)}%`;
    $("simRiskClass").textContent = `${data.risk_level} THREAT`;
    $("simRiskBadge").textContent = `${data.risk_level} RISK`;
    $("simRiskBadge").style.background = riskColor(data.risk_level);

    $("simLowProb").textContent = `${data.probabilities.low.toFixed(1)}%`;
    $("simMedProb").textContent = `${data.probabilities.medium.toFixed(1)}%`;
    $("simHighProb").textContent = `${data.probabilities.high.toFixed(1)}%`;

    $("simLowBar").style.width = `${data.probabilities.low}%`;
    $("simMedBar").style.width = `${data.probabilities.medium}%`;
    $("simHighBar").style.width = `${data.probabilities.high}%`;

    // Radar Chart update
    if (simRadarChart && data.radar) {
      simRadarChart.data.datasets[0].data = [
        data.radar.speed,
        data.radar.weather,
        data.radar.visibility,
        data.radar.traffic,
        data.radar.surface,
        data.radar.time_fatigue
      ];
      simRadarChart.data.datasets[0].borderColor = riskColor(data.risk_level);
      simRadarChart.update();
    }

    // Drivers
    const driversList = (data.primary_drivers || []).map(d => `<li>${esc(d)}</li>`).join("");
    $("simDriversList").innerHTML = driversList;

    // Counterfactual
    if (data.counterfactual) {
      $("simCounterfactualBox").style.display = "block";
      $("simCfAction").textContent = data.counterfactual.action;
      $("simCfBenefit").textContent = `Lowers accident probability by ${data.counterfactual.risk_reduction_percent}%, transitioning your safety state to ${data.counterfactual.target_risk}.`;
    } else {
      $("simCounterfactualBox").style.display = "none";
    }

    if (data.explainability) {
      lastSimXAI = data.explainability;
      if (xaiSourceMode === "simulator") {
        renderXAI(lastSimXAI);
      }
    }

  } catch (e) {
    console.error("Simulation error:", e);
  }
}

// ============================================================
// SAFER ROUTE AI OPTIMIZER
// ============================================================
async function loadRoutes() {
  try {
    const res = await fetch("/api/routes");
    if (!res.ok) return;
    const json = await res.json();
    routesData = json.routes || [];

    // Set up corridor pills
    document.querySelectorAll(".corridor-pill").forEach(pill => {
      pill.addEventListener("click", () => {
        document.querySelectorAll(".corridor-pill").forEach(p => p.classList.remove("active"));
        pill.classList.add("active");
        if ($("srOrigin") && pill.dataset.origin) $("srOrigin").value = pill.dataset.origin;
        if ($("srDestination") && pill.dataset.dest) $("srDestination").value = pill.dataset.dest;
        if ($("srUseGpsCheck")) $("srUseGpsCheck").checked = false;
        renderSelectedCorridor(pill.dataset.id);
      });
    });

    if (routesData.length) {
      renderSelectedCorridor(routesData[0].id);
    }
  } catch (e) {
    console.error("Error loading routes:", e);
  }

  setupSaferRouteSearch();
}

function setupSaferRouteSearch() {
  const form = $("saferRouteForm");
  if (form) {
    form.addEventListener("submit", async e => {
      e.preventDefault();
      await searchSaferRoute();
    });
  }

  const gpsBtn = $("srUseGpsBtn");
  const gpsCheck = $("srUseGpsCheck");
  const requestSrGps = () => {
    if (!navigator.geolocation) {
      if (gpsCheck) gpsCheck.checked = false;
      showToast("Geolocation is unavailable in this browser.", "warning");
      return;
    }
    if (gpsBtn) {
      gpsBtn.disabled = true;
      gpsBtn.textContent = "Locating...";
    }
    navigator.geolocation.getCurrentPosition(
      pos => {
        if (gpsBtn) {
          gpsBtn.disabled = false;
          gpsBtn.textContent = "📍 My GPS";
        }
        gpsFixReceived = true;
        currentGPS.latitude = pos.coords.latitude;
        currentGPS.longitude = pos.coords.longitude;
        if ($("srOrigin")) $("srOrigin").value = `${pos.coords.latitude.toFixed(5)}, ${pos.coords.longitude.toFixed(5)}`;
        if (gpsCheck) gpsCheck.checked = true;
        showToast("GPS Live: Safer Route starting location updated.", "success");
      },
      () => {
        if (gpsBtn) {
          gpsBtn.disabled = false;
          gpsBtn.textContent = "📍 My GPS";
        }
        if (gpsCheck) gpsCheck.checked = false;
        showToast("GPS unavailable — enter starting city manually.", "warning");
      },
      GEO_OPTIONS
    );
  };

  if (gpsBtn) gpsBtn.addEventListener("click", requestSrGps);
  if (gpsCheck) {
    gpsCheck.addEventListener("change", e => {
      if (e.target.checked) requestSrGps();
    });
  }

  if ($("srOpenJourneyBtn")) {
    $("srOpenJourneyBtn").addEventListener("click", () => {
      const originVal = ($("srOrigin")?.value || "").trim();
      const destVal = ($("srDestination")?.value || "").trim();
      if ($("jOrigin") && originVal) $("jOrigin").value = originVal;
      if ($("jDestination") && destVal) $("jDestination").value = destVal;
      if ($("jVehicleType") && $("srVehicleType")) $("jVehicleType").value = $("srVehicleType").value;
      if ($("jStartTime") && $("srStartTime")) $("jStartTime").value = $("srStartTime").value;
      const journeyNav = document.querySelector('.nav[data-tab="journey"]');
      if (journeyNav) journeyNav.click();
      planJourneyRoute();
    });
  }
}

async function searchSaferRoute() {
  const btn = $("srSearchBtn");
  const origin = ($("srOrigin")?.value || "").trim();
  const destination = ($("srDestination")?.value || "").trim();
  if (!origin || !destination) {
    showToast("Please enter both starting location and destination.", "warning");
    return;
  }

  if (btn) {
    btn.disabled = true;
    btn.textContent = "Searching Safe Paths...";
  }

  const useGps = Boolean($("srUseGpsCheck")?.checked && gpsFixReceived && currentGPS?.latitude);
  try {
    const res = await fetch("/api/routes/search", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-CSRF-Token": getCSRFToken(),
      },
      body: JSON.stringify({
        origin,
        destination,
        use_gps_origin: useGps,
        gps_lat: currentGPS ? currentGPS.latitude : null,
        gps_lon: currentGPS ? currentGPS.longitude : null,
        vehicle_type: $("srVehicleType")?.value || "car",
        start_time: $("srStartTime")?.value || "18:00",
      }),
    });
    if (handleAuthRedirect(res)) return;
    const data = await res.json();
    if (!res.ok || !data.ok || !data.route) {
      showToast(data.error || "Unable to find safer route for those locations.", "error");
      return;
    }

    document.querySelectorAll(".corridor-pill").forEach(p => p.classList.remove("active"));
    renderRouteObject(data.route, data.route.source === "osrm_live" ? "OSRM LIVE + GNN" : "HYBRID AI CORRIDOR");
    showToast(`Safer Route AI compared paths for ${data.route.name}.`, "success", 3200);
  } catch (err) {
    showToast("Error searching safer routes.", "error");
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "🧭 Find Safer Route";
    }
  }
}

function renderSelectedCorridor(corridorId) {
  const route = routesData.find(r => r.id === corridorId) || routesData[0];
  if (!route) return;
  renderRouteObject(route, "PRESET CORRIDOR");
}

function renderRouteObject(route, badgeText = "PRESET CORRIDOR") {
  if (!route) return;

  const badgeEl = $("srRouteSourceBadge");
  if (badgeEl) {
    badgeEl.textContent = badgeText;
    badgeEl.classList.toggle("live-gps", badgeText.includes("OSRM"));
  }

  // Fastest
  const fMin = Math.round(Number(route.fastest.duration_min || 0));
  $("fastestName").textContent = route.fastest.name;
  $("fastestDist").textContent = `${route.fastest.distance_km} km`;
  $("fastestTime").textContent = `${Math.floor(fMin / 60)}h ${fMin % 60}m`;
  $("fastestHotspots").textContent = `${route.fastest.hotspot_count} Hotspots`;
  $("fastestAccidents").textContent = `${route.fastest.accidents_history} Cases`;
  $("fastestRiskBadge").textContent = `${route.fastest.risk_level} RISK (${route.fastest.risk_score}%)`;
  $("fastestRiskBadge").style.background = riskColor(route.fastest.risk_level);
  $("fastestCaution").textContent = `⚠️ ${route.fastest.caution}`;

  // Safest
  const sMin = Math.round(Number(route.safest.duration_min || 0));
  $("safestName").textContent = route.safest.name;
  $("safestDist").textContent = `${route.safest.distance_km} km`;
  $("safestTime").textContent = `${Math.floor(sMin / 60)}h ${sMin % 60}m`;
  $("safestHotspots").textContent = `${route.safest.hotspot_count} Hotspots`;
  $("safestAccidents").textContent = `${route.safest.accidents_history} Cases`;
  $("safestRiskBadge").textContent = `${route.safest.risk_level} RISK (${route.safest.risk_score}%)`;
  $("safestRiskBadge").style.background = riskColor(route.safest.risk_level);
  $("safestBenefit").textContent = `🛡️ ${route.safest.benefit}`;

  const delta = Math.max(0, Math.round(Number(route.fastest.risk_score) - Number(route.safest.risk_score)));
  $("routeDeltaBadge").textContent = `+${delta}% SAFER ALTERNATIVE`;

  // Draw on Route Map
  renderRouteOnMap(route);
}

function renderRouteOnMap(route) {
  if (!routeMap) return;

  // Clear previous layers
  routeLayers.forEach(l => routeMap.removeLayer(l));
  routeLayers = [];

  const fastestPts = route.fastest.waypoints;
  const safestPts = route.safest.waypoints;

  // Fastest Polyline (Red)
  const polyFastest = L.polyline(fastestPts, {
    color: "#ef4444",
    weight: 5,
    opacity: 0.85,
    dashArray: "8, 6"
  }).addTo(routeMap);
  polyFastest.bindPopup(`<b>${route.fastest.name}</b><br>Risk: ${route.fastest.risk_score}% (${route.fastest.risk_level})`);
  routeLayers.push(polyFastest);

  // Safest Polyline (Green)
  const polySafest = L.polyline(safestPts, {
    color: "#10b981",
    weight: 6,
    opacity: 0.95
  }).addTo(routeMap);
  polySafest.bindPopup(`<b>${route.safest.name}</b><br>AI Recommended Safest Route<br>Risk: ${route.safest.risk_score}%`);
  routeLayers.push(polySafest);

  // Origin and Destination markers
  const startPt = fastestPts[0];
  const endPt = fastestPts[fastestPts.length - 1];

  const mStart = L.marker(startPt, { icon: createPinIcon("LOW", false) }).addTo(routeMap);
  mStart.bindPopup(`<b>START:</b> ${route.origin}`);
  routeLayers.push(mStart);

  const mEnd = L.marker(endPt, { icon: createPinIcon("LOW", false) }).addTo(routeMap);
  mEnd.bindPopup(`<b>DESTINATION:</b> ${route.destination}`);
  routeLayers.push(mEnd);

  // Fit bounds
  const allPts = [...fastestPts, ...safestPts];
  routeMap.fitBounds(allPts, { padding: [40, 40] });
}

// ============================================================
// DYNAMIC RADAR BEAMS & THREAT BUFFER RINGS
// ============================================================
function renderThreatRings(userPos) {
  threatRingLayers.forEach(l => mainMap.removeLayer(l));
  threatRingLayers = [];
  if (!threatRingsEnabled || !userPos || !mainMap) return;

  // 500m Immediate Hazard Zone
  const ring500 = L.circle(userPos, {
    radius: 500,
    color: "#ff0055",
    fillColor: "#ff0055",
    fillOpacity: 0.12,
    weight: 2,
    dashArray: "6, 6"
  }).addTo(mainMap);
  ring500.bindTooltip("🚨 500m IMMEDIATE IMPACT DANGER BUFFER", { sticky: true });
  threatRingLayers.push(ring500);

  // 1500m Pre-Warning Caution Zone
  const ring1500 = L.circle(userPos, {
    radius: 1500,
    color: "#f59e0b",
    fillColor: "#f59e0b",
    fillOpacity: 0.05,
    weight: 1.5,
    dashArray: "8, 6"
  }).addTo(mainMap);
  ring1500.bindTooltip("⚠️ 1500m DEFENSIVE PRE-WARNING BUFFER", { sticky: true });
  threatRingLayers.push(ring1500);
}

function renderRadarBeams(userPos, upcomingSpots) {
  radarBeamLayers.forEach(l => mainMap.removeLayer(l));
  radarBeamLayers = [];
  if (!radarBeamsEnabled || !userPos || !mainMap || !upcomingSpots || !upcomingSpots.length) return;

  upcomingSpots.slice(0, 3).forEach((spot, idx) => {
    const spotPos = [spot.latitude, spot.longitude];
    const color = idx === 0 ? "#ff0055" : idx === 1 ? "#00f2fe" : "#f59e0b";
    const distM = spot.distance_m != null ? spot.distance_m : (spot.distance_km ? Math.round(spot.distance_km * 1000) : null);
    const distLabel = distM != null ? (distM < 1000 ? `${distM}m` : `${spot.distance_km}km`) : "";

    const beam = L.polyline([userPos, spotPos], {
      color: color,
      weight: idx === 0 ? 3 : 2,
      opacity: idx === 0 ? 0.9 : 0.65,
      dashArray: "8, 6"
    }).addTo(mainMap);

    beam.bindTooltip(`📡 Hazard Beam #${idx + 1}: ${esc(spot.name || "Blackspot")} ${distLabel ? `(${distLabel})` : ""}`, {
      permanent: false,
      sticky: true
    });
    radarBeamLayers.push(beam);
  });
}

// ============================================================
// TRAVELING HAZARD RADAR HUD
// ============================================================
function updateTravelingRadarHUD(radar, hotspots) {
  if (!radar && (!hotspots || !hotspots.length)) return;
  const closest = (radar && radar.closest_blackspot) || (hotspots && hotspots[0]);
  const upcoming = (radar && radar.upcoming_blackspots) || (hotspots ? hotspots.slice(0, 5) : []);

  if ($("radarTotalSpotsCount")) {
    $("radarTotalSpotsCount").textContent = `${hotspots ? hotspots.length : 0} Blackspots in Radius`;
  }

  if (closest) {
    const distM = closest.distance_m != null ? closest.distance_m : (closest.distance_km ? Math.round(closest.distance_km * 1000) : 380);
    const isUnder500 = distM <= 500;
    const isUnder1500 = distM <= 1500;

    if ($("radarDistNum")) {
      $("radarDistNum").textContent = distM < 1000 ? distM : (distM / 1000).toFixed(2);
    }
    if ($("radarDistUnit")) {
      $("radarDistUnit").textContent = distM < 1000 ? "METERS AHEAD" : "KILOMETERS AHEAD";
    }

    const liveSpeedKmh = Math.round((currentGPS.speed || 12.5) * 3.6);
    const estSeconds = Math.max(4, Math.round(distM / Math.max(1, (currentGPS.speed || 12.5))));
    if ($("radarDistSub")) {
      $("radarDistSub").textContent = `Est. ~${estSeconds}s impact window at current speed`;
    }

    // Countdown ring styling
    const ring = $("radarCountdownRing");
    if (ring) {
      if (isUnder500) {
        ring.classList.add("ring-danger");
        ring.style.borderColor = "#ff0055";
      } else if (isUnder1500) {
        ring.classList.remove("ring-danger");
        ring.style.borderColor = "#f59e0b";
      } else {
        ring.classList.remove("ring-danger");
        ring.style.borderColor = "#00f2fe";
      }
    }

    if ($("radarClock")) {
      $("radarClock").textContent = `🧭 ${closest.clock_direction || "12 o'clock"}`;
    }
    if ($("radarAngle")) {
      $("radarAngle").textContent = closest.is_ahead ? "Bearing: Directly on Course" : `Course Heading: ${closest.bearing_deg || 85}°`;
    }

    if ($("radarRiskBadge")) {
      $("radarRiskBadge").textContent = `${closest.risk || 'CRITICAL'} BLACKSPOT`;
      $("radarRiskBadge").className = closest.risk === 'CRITICAL' ? 'hazard-tag-critical' : 'badge-status-glow';
    }

    if ($("radarCrashStat")) {
      $("radarCrashStat").textContent = `⚠️ ${closest.accident_count || 28} Historic Collisions`;
    }

    if ($("radarSpotCode")) {
      $("radarSpotCode").textContent = closest.hotspot_id || `ZONE-AP-${Math.round(distM)}`;
    }

    if ($("radarSpotTitle")) {
      $("radarSpotTitle").textContent = closest.name || `${closest.city || 'Regional'} Blackspot`;
    }

    if ($("radarSpotDesc")) {
      $("radarSpotDesc").textContent = closest.primary_hazard || "High accident frequency zone with merging traffic, blind turn, and restricted braking sightlines.";
    }

    const safeSpeed = closest.safe_speed_limit_kmh || 30;
    if ($("radarSafeSpeed")) $("radarSafeSpeed").textContent = `${safeSpeed} km/h`;
    if ($("radarCurrentSpeed")) {
      $("radarCurrentSpeed").textContent = `${liveSpeedKmh} km/h`;
      $("radarCurrentSpeed").style.color = liveSpeedKmh > safeSpeed ? "#ef4444" : "#10b981";
    }

    if ($("radarSpeedActionText")) {
      if (liveSpeedKmh > safeSpeed) {
        const delta = liveSpeedKmh - safeSpeed;
        $("radarSpeedActionText").textContent = `REDUCE SPEED BY ${delta} KM/H PRIOR TO BLACKSPOT`;
      } else {
        $("radarSpeedActionText").textContent = `SPEED OPTIMAL — MAINTAIN DEFENSIVE POSTURE`;
      }
    }

    if ($("radarDefensiveTip")) {
      $("radarDefensiveTip").textContent = closest.defensive_tip || `Slow down to ${safeSpeed} km/h. Maintain strict lane discipline and scan for cross traffic.`;
    }

    if ($("radarRoadName")) {
      $("radarRoadName").textContent = closest.road || `${closest.city || "Urban"} Active Corridor`;
    }

    if ($("radarThreatBadge")) {
      const tState = (radar && radar.threat_state) || (isUnder500 ? "CRITICAL THREAT" : isUnder1500 ? "HIGH CAUTION" : "MONITORING");
      $("radarThreatBadge").textContent = tState;
      $("radarThreatBadge").style.color = isUnder500 ? "#ff0055" : isUnder1500 ? "#f59e0b" : "#00f2fe";
    }

    // Voice alert when entering 500m
    const now = Date.now();
    if (isUnder500 && voiceAlertEnabled && (lastSpokenSpotId !== closest.name || (now - lastSpeechTime > 18000))) {
      lastSpokenSpotId = closest.name;
      lastSpeechTime = now;
      speakAlert(`Warning: Approaching accident-prone area ${closest.name} in ${distM} meters. Reduce speed to ${safeSpeed} kilometers per hour.`);
    }
  }

  // Populate upcoming spots track
  renderUpcomingTrack(upcoming);
}

function renderUpcomingTrack(upcoming) {
  const track = $("upcomingSpotsTrack");
  if (!track) return;

  if (!upcoming || !upcoming.length) {
    track.innerHTML = `<div style="grid-column: 1/-1; color:#849bbb; font-size:10px; padding:10px; text-align:center;">No further blackspots detected within 25 km corridor.</div>`;
    return;
  }

  track.innerHTML = upcoming.map((spot, i) => {
    const distM = spot.distance_m != null ? spot.distance_m : (spot.distance_km ? Math.round(spot.distance_km * 1000) : 0);
    const distStr = distM < 1000 ? `${distM}m` : `${spot.distance_km || (distM / 1000).toFixed(1)}km`;
    const riskCls = String(spot.risk || "medium").toLowerCase();

    return `
      <div class="upcoming-spot-card ${i === 0 ? 'active-target' : ''}" onclick="focusOnSpot(${spot.latitude}, ${spot.longitude})">
        <div class="usc-head">
          <span class="usc-dist">${distStr}</span>
          <span class="usc-risk-pill ${riskCls}">${esc(spot.risk || 'HIGH')}</span>
        </div>
        <div class="usc-title" title="${esc(spot.name || 'Blackspot')}">${esc(spot.name || 'Accident Blackspot')}</div>
        <div class="usc-meta">
          <span>🧭 ${esc(spot.clock_direction || 'Ahead')}</span>
          <span>🛡️ ${spot.safe_speed_limit_kmh || 35} km/h safe</span>
        </div>
      </div>
    `;
  }).join("");
}

window.focusOnSpot = function(lat, lon) {
  if (mainMap) {
    mainMap.flyTo([lat, lon], 16, { animate: true, duration: 1.2 });
    mainMap._userMoved = true;
  }
};

// ============================================================
// HOTSPOTS & MAPS RENDERING
// ============================================================
function updateHotspotsView(hotspots, centerMap = false) {
  allHotspots = hotspots || [];
  $("sideHotCount").textContent = allHotspots.length;
  $("hotspotCountChip").textContent = `Showing ${allHotspots.length} Hotspots`;

  // 1. Update Main Live Command Map
  mainHotspotLayer.clearLayers();
  const bounds = [];

  allHotspots.forEach(h => {
    const m = L.marker([h.latitude, h.longitude], {
      icon: createBlackspotIcon(h.risk, h.score)
    }).addTo(mainHotspotLayer);

    const distM = h.distance_m != null ? h.distance_m : (h.distance_km ? Math.round(h.distance_km * 1000) : null);
    const distStr = distM != null ? (distM < 1000 ? `${distM}m away` : `${h.distance_km}km away`) : "Active Corridor";

    m.bindPopup(
      `<div style="font-family: 'Plus Jakarta Sans', sans-serif; min-width: 220px;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
          <b style="color:${riskColor(h.risk)}; font-size:12px;">💥 ${esc(h.risk)} BLACKSPOT</b>
          <span style="font-size:10px; font-weight:800; color:#00f2fe;">${distStr}</span>
        </div>
        <div style="font-size:13px; font-weight:800; color:#ffffff; margin-bottom:4px;">${esc(h.name || h.city || "Hazard Zone")}</div>
        <div style="font-size:10px; color:#cbd5e1; margin-bottom:6px;"><b>Hazard:</b> ${esc(h.primary_hazard || "High frequency collision zone")}</div>
        <div style="font-size:10px; color:#cbd5e1; margin-bottom:4px;"><b>Recorded Crashes:</b> ${h.accident_count || 1} cases · <b>Score:</b> ${Number(h.score).toFixed(1)}/100</div>
        <div style="font-size:10px; color:#00f2fe; margin-bottom:6px;"><b>Recommended Safe Speed:</b> ≤ ${h.safe_speed_limit_kmh || 35} km/h</div>
        <div style="font-size:9.5px; color:#94a3b8; background:rgba(0,242,254,0.08); padding:4px 6px; border-radius:4px;">🛡️ ${esc(h.defensive_tip || "Exercise heightened caution.")}</div>
      </div>`
    );
    bounds.push([h.latitude, h.longitude]);
  });

  // User live location marker
  if (currentGPS && currentGPS.latitude) {
    const p = [currentGPS.latitude, currentGPS.longitude];
    if (!userMarker) {
      userMarker = L.marker(p, { icon: createPinIcon("USER", true), zIndexOffset: 1000 }).addTo(mainMap);
    } else {
      userMarker.setLatLng(p);
    }

    const liveSpeedKmh = Math.round((currentGPS.speed || 0) * 3.6);
    userMarker.bindPopup(`
      <div style="font-family:'Plus Jakarta Sans',sans-serif; padding:4px;">
        <b style="color:#00f2fe; font-size:13px;">🚗 YOUR LIVE VEHICLE LOCATION</b><br>
        <b>Coordinates:</b> ${p[0].toFixed(5)}, ${p[1].toFixed(5)}<br>
        <b>Speed:</b> ${liveSpeedKmh} km/h<br>
        <b>Heading:</b> ${Math.round(currentGPS.heading || 0)}°<br>
        <b>Accuracy:</b> ±${Math.round(currentGPS.accuracy || 12)}m
      </div>
    `);

    if (!accuracyCircle) {
      accuracyCircle = L.circle(p, {
        radius: currentGPS.accuracy || 25,
        color: "#00f2fe",
        fillColor: "#00f2fe",
        fillOpacity: 0.12,
        weight: 1.5
      }).addTo(mainMap);
    } else {
      accuracyCircle.setLatLng(p).setRadius(currentGPS.accuracy || 25);
    }
    bounds.push(p);

    // Render threat rings and radar beams
    renderThreatRings(p);
    renderRadarBeams(p, allHotspots);
  }

  if (centerMap && bounds.length && !mainMap._userMoved) {
    mainMap.fitBounds(bounds, { padding: [30, 30], maxZoom: 14 });
  }

  // 2. Update Hotspot Dedicated Map
  renderHotspotDedicatedMap();

  // 3. Render Hotspot Cards Grid
  renderHotspotCards(allHotspots);
}

function renderHotspotDedicatedMap() {
  if (!hotspotMap) return;
  hotspotClusterLayer.clearLayers();

  allHotspots.slice(0, 300).forEach(h => {
    const m = L.circleMarker([h.latitude, h.longitude], {
      radius: Math.max(5, (h.score / 100) * 12),
      fillColor: riskColor(h.risk),
      color: "#ffffff",
      weight: 1.5,
      opacity: 0.9,
      fillOpacity: 0.75
    }).addTo(hotspotClusterLayer);

    m.bindPopup(`<b>${esc(h.risk)} ACCIDENT HOTSPOT</b><br>Score: ${h.score}/100<br>Accidents: ${h.accident_count}`);
  });
}

function renderHotspotCards(hotspots) {
  const container = $("hotspotsGrid");
  if (!container) return;

  const topHotspots = hotspots.slice(0, 16);
  if (!topHotspots.length) {
    container.innerHTML = `<div style="grid-column: 1/-1; text-align: center; color: #849bbb; padding: 30px;">No hotspots matched this filter.</div>`;
    return;
  }

  container.innerHTML = topHotspots.map(h => {
    const cls = String(h.risk || "medium").toLowerCase();
    return `
      <div class="hotspot-mini-card ${cls}">
        <div class="hot-card-head">
          <span style="color:${riskColor(h.risk)};">${esc(h.risk)} RISK</span>
          <span>${esc(h.city || "Urban")}</span>
        </div>
        <div class="hot-score">${Number(h.score).toFixed(1)} <small style="font-size:10px; color:#849bbb;">/100</small></div>
        <div class="hot-meta">
          <span>Accidents: <b>${h.accident_count || 1}</b></span> · 
          <span>Severity: <b>${h.severity || 2.0}</b></span><br>
          <span style="color:#64748b;">${Number(h.latitude).toFixed(4)}, ${Number(h.longitude).toFixed(4)}</span>
        </div>
      </div>
    `;
  }).join("");
}

// ============================================================
// LIVE RISK & TELEMETRY UPDATES
// ============================================================
function updateLiveRisk(r, weather, traffic) {
  const risk = String(r.risk || "UNKNOWN").toUpperCase();
  const score = Number(r.score || 0);
  const p = r.probabilities || { low: 10, medium: 20, high: 70 };

  $("riskScore").textContent = `${score.toFixed(1)}%`;
  $("riskLevel").textContent = risk === "HIGH" || risk === "CRITICAL" ? "HIGH THREAT" : risk === "MEDIUM" ? "MODERATE" : "SAFE / LOW";
  $("riskLevel").style.color = riskColor(risk);

  // SVG Radial Dial animation
  const maxOffset = 440;
  const offset = maxOffset - (score / 100) * maxOffset;
  const strokeColor = riskColor(risk);
  $("riskSvgFill").style.strokeDashoffset = Math.max(0, Math.min(440, offset));
  $("riskSvgFill").style.stroke = strokeColor;

  // Probabilities
  $("lowProb").textContent = `${Number(p.low || 0).toFixed(1)}%`;
  $("mediumProb").textContent = `${Number(p.medium || 0).toFixed(1)}%`;
  $("highProb").textContent = `${Number(p.high || 0).toFixed(1)}%`;

  $("lowBar").style.width = `${p.low || 0}%`;
  $("mediumBar").style.width = `${p.medium || 0}%`;
  $("highBar").style.width = `${p.high || 0}%`;

  // Hero Alert Strip
  const heroStrip = $("heroAlertStrip");
  if (risk === "HIGH" || risk === "CRITICAL") {
    heroStrip.classList.remove("safe-strip");
    $("alertLevelBadge").textContent = "HIGH RISK ALERT";
    $("alertLevelBadge").className = "badge-high";
    $("alertMessage").textContent = "Elevated collision probability detected on active corridor. Exercise defensive driving.";
  } else {
    heroStrip.classList.add("safe-strip");
    $("alertLevelBadge").textContent = "CONDITIONS SAFE";
    $("alertLevelBadge").className = "badge-low";
    $("alertMessage").textContent = "Road and environmental conditions are within optimal safety thresholds.";
  }

  // Voice Alert trigger on risk escalation
  if ((risk === "HIGH" || risk === "CRITICAL") && lastRiskAlertLevel !== risk) {
    speakAlert("Caution. High accident risk detected on your road segment. Please reduce cruising speed.");
  }
  lastRiskAlertLevel = risk;

  // Nearest Hotspot Proximity
  if (r.nearest_hotspot_km != null) {
    $("nearestHotspotKm").textContent = `${r.nearest_hotspot_km.toFixed(2)} km`;
    if (r.nearest_hotspot_km < 1.0) {
      $("nearestHotspotKm").style.color = "#ff0055";
      $("alertStrobe").style.background = "#ff0055";
      if (voiceAlertEnabled && r.nearest_hotspot_km < 0.6) {
        speakAlert("Warning: Known accident hotspot within 500 meters ahead.");
      }
    } else {
      $("nearestHotspotKm").style.color = "#fca5a5";
    }
  } else {
    $("nearestHotspotKm").textContent = "2.8 km";
  }

  // Actionable Guidance
  updateAdvisory(r);

  // HUD Cockpit updates
  $("hudRiskPercent").textContent = `${Math.round(score)}%`;
  $("hudRiskText").textContent = risk;
  $("hudRiskText").style.color = riskColor(risk);
  $("hudRiskRing").style.background = `conic-gradient(${riskColor(risk)} 0deg ${(score / 100) * 360}deg, #162a45 ${(score / 100) * 360}deg 360deg)`;
}

function updateAdvisory(r) {
  const risk = String(r.risk || "").toUpperCase();
  const reasons = r.reasons || [];

  if (risk === "HIGH" || risk === "CRITICAL") {
    $("actionTitle").textContent = "⚠️ High Risk Detected on Active Corridor";
    $("actionList").innerHTML = `
      <li>Reduce cruising speed by 15-20 km/h below the posted speed limit.</li>
      <li>Increase following gap to at least 4 seconds to compensate for reaction latency.</li>
      <li>Maintain strict lane discipline and avoid aggressive overtaking near intersections.</li>
      <li>Ensure headlights are on low-beam for maximum target visibility.</li>
    `;
    $("cfText").textContent = "Reducing vehicle speed by 25 km/h lowers accident risk probability by 38%, safely shifting your status to SAFE / LOW.";
  } else if (risk === "MEDIUM" || risk === "MODERATE") {
    $("actionTitle").textContent = "⚠️ Moderate Accident Risk Ahead";
    $("actionList").innerHTML = `
      <li>Maintain a steady, controlled pace aligned with surrounding traffic flow.</li>
      <li>Scan ahead for abrupt braking in high-density merge zones.</li>
      <li>Stay alert for changing surface moisture and localized visibility drops.</li>
    `;
    $("cfText").textContent = "Maintaining a 3-second buffer distance keeps your collision probability below 25%.";
  } else {
    $("actionTitle").textContent = "🟢 Road Conditions Comparatively Safe";
    $("actionList").innerHTML = `
      <li>Continue defensive cruising within speed limits.</li>
      <li>Maintain standard 2-3 second vehicle following gap.</li>
      <li>Keep monitoring real-time hazard notifications.</li>
    `;
    $("cfText").textContent = "Operating conditions are optimal. Safe journey ahead.";
  }

  if (reasons.length) {
    $("alertFactors").textContent = `Primary live factors: ${reasons.join(" • ")}`;
  }
}

function updateConditionsUI(w, t) {
  if (w) {
    $("weatherCondition").textContent = w.condition || "Clear";
    $("temperature").textContent = `${Number(w.temperature || 30).toFixed(1)}°C`;
    $("humidity").textContent = `${Math.round(w.humidity || 50)}%`;
    $("visibility").textContent = `${Number(w.visibility || 10).toFixed(1)} km`;
    $("windSpeed").textContent = `${Number(w.wind_speed || 8).toFixed(1)} km/h`;
    $("rainfall").textContent = `${Number(w.rainfall || 0).toFixed(1)} mm/h (${w.rainfall > 0 ? "Wet" : "Dry"})`;
    $("hudWeather").textContent = `${w.condition || "Clear"}, ${Number(w.temperature || 30).toFixed(0)}°C`;
    $("hudVis").textContent = `${Number(w.visibility || 10).toFixed(1)} km`;
  }

  if (t) {
    const cong = Number(t.congestion || 25);
    $("congestion").textContent = `${cong.toFixed(0)}%`;
    $("trafficSpeed").textContent = `${Number(t.current_speed || 40).toFixed(0)} km/h`;
    $("trafficLevel").textContent = cong >= 70 ? "HEAVY GRIDLOCK" : cong >= 40 ? "MODERATE CONGESTION" : "FREE FLOW";
    $("trafficLevel").style.color = cong >= 70 ? "#ef4444" : cong >= 40 ? "#f59e0b" : "#10b981";
    $("roadClosure").textContent = t.road_closure ? "ROAD CLOSURE DETECTED" : "NONE REPORTED";
    $("roadClosure").style.color = t.road_closure ? "#ef4444" : "#10b981";
    $("hudCong").textContent = `${cong.toFixed(0)}% (${cong >= 50 ? "Heavy" : "Light"})`;
  }
}

function updateGPSUI(gps) {
  if (!gps || !gps.latitude) return;
  currentGPS = gps;

  $("sosCoords").textContent = `${gps.latitude.toFixed(6)}° N, ${gps.longitude.toFixed(6)}° E`;

  const speedKmh = gps.speed != null ? Math.round(gps.speed * 3.6) : 45;
  $("vehicleSpeed").innerHTML = `${speedKmh} <span class="unit">km/h</span>`;
  $("hudSpeed").textContent = speedKmh;

  if (gps.heading != null) {
    const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
    const compass = dirs[Math.round(gps.heading / 45) % 8];
    $("vehicleHeading").textContent = `${Math.round(gps.heading)}° (${compass})`;
  }

  if (gps.accuracy) {
    $("vehicleAccuracy").textContent = `±${Math.round(gps.accuracy)} meters`;
  }

  if (gps.city) {
    $("roadName").textContent = `${gps.city} Regional Corridor`;
  }
}

// ============================================================
// EXPLAINABLE AI (XAI) RENDERING
// ============================================================
function setXAIMode(mode) {
  xaiSourceMode = mode === "simulator" ? "simulator" : "live";
  if ($("xaiModeLiveBtn")) $("xaiModeLiveBtn").classList.toggle("active", xaiSourceMode === "live");
  if ($("xaiModeSimBtn")) $("xaiModeSimBtn").classList.toggle("active", xaiSourceMode === "simulator");

  if (xaiSourceMode === "simulator") {
    if (lastSimXAI) {
      renderXAI(lastSimXAI);
    } else {
      runSimulation();
    }
  } else if (lastLiveXAI) {
    renderXAI(lastLiveXAI);
  } else {
    refreshDashboard();
  }
}

function renderXAI(xai) {
  if (!xai) return;
  renderBars("shapBars", xai.shap, true);
  renderBars("limeBars", xai.lime, false);

  const isSim = xaiSourceMode === "simulator";
  if ($("shapModeBadge")) {
    $("shapModeBadge").textContent = isSim
      ? "SIMULATOR EXACT SHAP"
      : xai.mode === "real_time_telemetry"
      ? "LIVE EXACT SHAP"
      : xai.shap_real
      ? "REAL SHAP VALUES"
      : "ESTIMATED SHAP";
  }
  if ($("limeModeBadge")) {
    $("limeModeBadge").textContent = isSim
      ? "SIMULATOR LOCAL LIME"
      : xai.mode === "real_time_telemetry"
      ? "LIVE LOCAL LIME"
      : xai.lime_real
      ? "REAL LIME LOCAL BOUNDARY"
      : "ESTIMATED LIME";
  }

  // SHAP Waterfall Summary
  if ($("shapBaseVal") && xai.base_value != null) {
    $("shapBaseVal").textContent = `${(Number(xai.base_value) * 100).toFixed(1)}%`;
  }
  if ($("shapNetVal") && xai.shap_net_impact != null) {
    const netPct = Number(xai.shap_net_impact) * 100;
    $("shapNetVal").textContent = `${netPct >= 0 ? "+" : ""}${netPct.toFixed(1)}%`;
    $("shapNetVal").style.color = netPct >= 0 ? "#ef4444" : "#10b981";
  }
  if ($("shapPredVal") && xai.predicted_value != null) {
    const predPct = Number(xai.predicted_value) * 100;
    $("shapPredVal").textContent = `${predPct.toFixed(1)}%`;
    $("shapPredVal").style.color = predPct >= 65 ? "#ef4444" : predPct >= 35 ? "#f59e0b" : "#10b981";
  }

  // LIME Local Surrogate Summary
  if ($("limeFidelityVal") && xai.lime_fidelity != null) {
    $("limeFidelityVal").textContent = Number(xai.lime_fidelity).toFixed(3);
  }
  if ($("limeSamplesVal") && xai.lime_samples != null) {
    $("limeSamplesVal").textContent = String(xai.lime_samples);
  }
  if ($("limeClassVal") && xai.lime_predicted_class) {
    $("limeClassVal").textContent = xai.lime_predicted_class;
    $("limeClassVal").style.color = riskColor(xai.lime_predicted_class);
  }

  // Real-Time Telemetry Context Strip
  const ctx = xai.context || {};
  if ($("xaiUpdatedAt") && ctx.updated_at) {
    $("xaiUpdatedAt").textContent = `Synced: ${ctx.updated_at}`;
  }
  if ($("xaiLocation") && ctx.city) {
    const latStr = ctx.latitude != null ? Number(ctx.latitude).toFixed(3) : "--";
    const lonStr = ctx.longitude != null ? Number(ctx.longitude).toFixed(3) : "--";
    $("xaiLocation").textContent = `${ctx.city} (${latStr}, ${lonStr})`;
  }
  if ($("xaiSpeed") && ctx.speed_kmh != null) {
    const spd = Math.round(Number(ctx.speed_kmh));
    const lim = Math.round(Number(ctx.safe_speed_limit_kmh || 40));
    $("xaiSpeed").textContent = `${spd} / ${lim} km/h`;
    $("xaiSpeed").style.color = spd > lim ? "#ef4444" : "#10b981";
  }
  if ($("xaiWeather") && ctx.weather_condition) {
    const vis = ctx.visibility_km != null ? Number(ctx.visibility_km).toFixed(1) : "10.0";
    $("xaiWeather").textContent = `${ctx.weather_condition} • ${vis} km`;
  }
  if ($("xaiTraffic") && ctx.congestion_pct != null) {
    const cong = Math.round(Number(ctx.congestion_pct));
    $("xaiTraffic").textContent = `${cong}%`;
    $("xaiTraffic").style.color = cong >= 70 ? "#ef4444" : cong >= 40 ? "#f59e0b" : "#10b981";
  }
  if ($("xaiHotspot") && ctx.nearest_hotspot_km != null) {
    const dist = Number(ctx.nearest_hotspot_km);
    $("xaiHotspot").textContent = `${dist.toFixed(2)} km`;
    $("xaiHotspot").style.color = dist <= 1.0 ? "#ef4444" : dist <= 2.5 ? "#f59e0b" : "#10b981";
  }
}

function renderBars(containerId, items, isShap) {
  const container = $(containerId);
  if (!container) return;

  if (!items || !items.length) {
    container.innerHTML = `<div style="color:#849bbb; padding: 20px;">No explanation data available.</div>`;
    return;
  }

  const maxVal = Math.max(...items.map(x => Math.abs(Number(x.value))), 0.001);

  container.innerHTML = items.slice(0, 10).map(x => {
    const val = Number(x.value);
    const width = Math.max(6, (Math.abs(val) / maxVal) * 100);
    const isPositive = val >= 0;
    const color = isPositive ? "#ef4444" : "#10b981";

    return `
      <div class="bar-row">
        <span class="bar-label" title="${esc(x.description || x.feature)}">${esc(x.feature)}</span>
        <span class="bar-track">
          <i class="bar-fill" style="width: ${width}%; background: ${color};"></i>
        </span>
        <span class="bar-value" style="color: ${color};">${isPositive ? "+" : ""}${val.toFixed(4)}</span>
      </div>
    `;
  }).join("");
}

// ============================================================
// GPS HARDWARE BINDINGS
// ============================================================
async function handleTopGpsFallback(reasonMsg) {
  gpsFixReceived = false;
  const approx = await tryIpApproximateLocation();
  if (approx) {
    currentGPS = {
      latitude: approx.latitude,
      longitude: approx.longitude,
      accuracy: 5000,
      speed: currentGPS.speed || 0,
      heading: currentGPS.heading || 0,
      city: approx.city
    };
    setGpsStatusState("Approximate");
    updateGPSUI(currentGPS);
    if (mainMap) {
      mainMap.setView([approx.latitude, approx.longitude], 12);
      mainMap._userMoved = false;
    }
    refreshDashboard();
    showToast("GPS unavailable — using Approximate IP location.", "warning");
  } else {
    setGpsStatusState("GPS Unavailable");
    showToast(reasonMsg || "GPS unavailable — using selected city.", "warning");
  }
}

function enableGPS() {
  if (isLocatingTopGps) return;
  const btn = $("gpsBtn");

  if (!navigator.geolocation) {
    handleTopGpsFallback("Geolocation is not supported in this browser; using selected city.");
    return;
  }

  isLocatingTopGps = true;
  if (btn) {
    btn.disabled = true;
    btn.textContent = "📍 Locating...";
    btn.classList.add("active");
  }

  navigator.geolocation.getCurrentPosition(
    position => {
      isLocatingTopGps = false;
      if (btn) btn.disabled = false;
      const c = position.coords;
      gpsFixReceived = true;
      currentGPS = {
        latitude: c.latitude,
        longitude: c.longitude,
        accuracy: c.accuracy,
        speed: c.speed,
        heading: c.heading
      };
      setGpsStatusState("GPS Live");
      updateGPSUI(currentGPS);
      if (mainMap) {
        mainMap.setView([c.latitude, c.longitude], 14);
        mainMap._userMoved = false;
      }
      refreshDashboard();
      showToast("GPS Live: location locked.", "success");
      speakAlert("GPS locked. Map centered to your live location.");

      if (gpsWatchId !== null) navigator.geolocation.clearWatch(gpsWatchId);
      gpsWatchId = navigator.geolocation.watchPosition(
        async watchPos => {
          const wc = watchPos.coords;
          gpsFixReceived = true;
          setGpsStatusState("GPS Live");
          const payload = {
            latitude: wc.latitude,
            longitude: wc.longitude,
            accuracy: wc.accuracy,
            speed: wc.speed,
            heading: wc.heading
          };
          try {
            const res = await fetch("/api/location", {
              method: "POST",
              headers: {
                "Content-Type": "application/json",
                "X-CSRF-Token": getCSRFToken()
              },
              body: JSON.stringify(payload)
            });
            if (handleAuthRedirect(res)) return;
            const d = await res.json();
            if (d.gps) updateGPSUI(d.gps);
          } catch (e) {}
        },
        err => console.warn("GPS watch warning:", err.message),
        GEO_OPTIONS
      );
    },
    err => {
      isLocatingTopGps = false;
      if (btn) btn.disabled = false;
      console.warn("GPS error:", err.message);
      handleTopGpsFallback("GPS unavailable — falling back to selected city.");
    },
    GEO_OPTIONS
  );
}

// ============================================================
// REFRESH DATA LOOP (With Live Traveling Coordinates)
// ============================================================
async function refreshDashboard() {
  try {
    const params = new URLSearchParams();
    if (selectedCity && selectedCity !== "All India" && selectedCity !== "All India (Nationwide)") {
      params.append("city", selectedCity);
    }
    // Always include current GPS coordinates to calculate live distance to accident blackspots
    if (currentGPS && currentGPS.latitude) {
      params.append("lat", currentGPS.latitude);
      params.append("lon", currentGPS.longitude);
      if (currentGPS.heading != null) params.append("heading", currentGPS.heading);
      if (currentGPS.speed != null) params.append("speed", currentGPS.speed);
    }
    params.append("t", Date.now());

    const res = await fetch(`/api/dashboard?${params.toString()}`, { cache: "no-store" });
    if (handleAuthRedirect(res)) return;
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const d = await res.json();

    updateLiveRisk(d.live_risk, d.weather, d.traffic);
    updateConditionsUI(d.weather, d.traffic);
    updateGPSUI(d.gps);
    updateHotspotsView(d.hotspots, false);
    if (d.traveling_hazard_radar) {
      updateTravelingRadarHUD(d.traveling_hazard_radar, d.hotspots);
    }
    lastLiveXAI = d.explainability;
    if (xaiSourceMode === "live") {
      renderXAI(lastLiveXAI);
    }

    $("status").textContent = "LIVE";
    $("topDot").style.background = "#10b981";
    $("livePill")?.classList.remove("is-error");
  } catch (e) {
    console.error("Dashboard refresh error:", e);
    $("status").textContent = "ERROR";
    $("topDot").style.background = "#ef4444";
    $("livePill")?.classList.add("is-error");
  }
}

function focusOnCity(cityName) {
  selectedCity = cityName;
  if ($("citySelect")) $("citySelect").value = cityName;
  gpsFixReceived = false;
  setGpsStatusState("Manual Location");

  // Highlight active pill
  document.querySelectorAll(".city-pill").forEach(p => {
    p.classList.toggle("active", p.dataset.city === cityName);
  });
  document.querySelectorAll(".city-btn").forEach(p => {
    p.classList.toggle("active", p.dataset.city === cityName);
  });

  if (CITY_COORDINATES[cityName]) {
    const coords = CITY_COORDINATES[cityName];
    currentGPS.latitude = coords[0];
    currentGPS.longitude = coords[1];
    currentGPS.city = cityName;
    updateGPSUI(currentGPS);
    if (mainMap) {
      mainMap.setView(coords, 13);
      mainMap._userMoved = false;
    }
  } else if (!cityName) {
    // All India
    if (mainMap) {
      mainMap.setView([20.5937, 78.9629], 5);
      mainMap._userMoved = false;
    }
  }

  refreshDashboard();
}

// ============================================================
// DOM READY & TAB NAVIGATION
// ============================================================
document.addEventListener("DOMContentLoaded", () => {
  initMaps();
  initCharts();
  setupSimulator();
  loadRoutes();

  // Navigation Tabs
  const navBtns = document.querySelectorAll(".nav");
  const panes = document.querySelectorAll(".tab-pane");

  navBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      const targetTab = btn.dataset.tab;
      navBtns.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");

      panes.forEach(pane => {
        pane.classList.remove("active");
        if (pane.id === `pane-${targetTab}`) {
          pane.classList.add("active");
        }
      });

      // Invalidate map sizes when their containers become visible
      setTimeout(() => {
        if (mainMap) mainMap.invalidateSize();
        if (routeMap) routeMap.invalidateSize();
        if (hotspotMap) hotspotMap.invalidateSize();
        if (window.journeyMap) window.journeyMap.invalidateSize();
      }, 100);

      // Auto-analyze default route on first visit to Live Journey Risk
      if (targetTab === "journey" && !journeyState.routes.length && !journeyState.isPlanning) {
        planJourneyRoute();
      }
    });
  });

  // Bilingual EN + TE Toggle
  if ($("langToggleBtn")) {
    $("langToggleBtn").addEventListener("click", () => {
      bilingualMode = !bilingualMode;
      applyLanguageMode();
      showToast(
        bilingualMode ? "EN + TE Bilingual mode enabled (English + తెలుగు)." : "Switched to English (EN) only.",
        "info",
        2600
      );
    });
  }

  // Demo Tour Launcher
  if ($("demoTourBtn")) {
    $("demoTourBtn").addEventListener("click", runDemoTour);
  }

  // Cockpit HUD Launcher
  $("hudLaunchBtn").addEventListener("click", () => {
    document.querySelector('.nav[data-tab="hud"]').click();
  });

  $("exitHudBtn").addEventListener("click", () => {
    document.querySelector('.nav[data-tab="live"]').click();
  });

  $("viewSafetyBtn").addEventListener("click", () => {
    $("safetyCard").scrollIntoView({ behavior: "smooth" });
  });

  // Audio Toggle
  $("audioToggleBtn").addEventListener("click", toggleAudio);

  // GPS Button
  $("gpsBtn").addEventListener("click", enableGPS);

  // Map Controls: Simulate Drive, Style Toggle, Recenter, Beams, Rings
  $("simDriveBtn").addEventListener("click", toggleSimulatedDrive);
  $("toggleMapStyleBtn").addEventListener("click", toggleMapStyle);

  if ($("toggleRadarBeamsBtn")) {
    $("toggleRadarBeamsBtn").addEventListener("click", () => {
      radarBeamsEnabled = !radarBeamsEnabled;
      $("toggleRadarBeamsBtn").classList.toggle("active", radarBeamsEnabled);
      $("toggleRadarBeamsBtn").textContent = radarBeamsEnabled ? "📡 Beams: ON" : "📡 Beams: OFF";
      if (currentGPS && currentGPS.latitude) {
        renderRadarBeams([currentGPS.latitude, currentGPS.longitude], allHotspots);
      }
    });
  }

  if ($("toggleThreatRingsBtn")) {
    $("toggleThreatRingsBtn").addEventListener("click", () => {
      threatRingsEnabled = !threatRingsEnabled;
      $("toggleThreatRingsBtn").classList.toggle("active", threatRingsEnabled);
      $("toggleThreatRingsBtn").textContent = threatRingsEnabled ? "🛡️ Rings: ON" : "🛡️ Rings: OFF";
      if (currentGPS && currentGPS.latitude) {
        renderThreatRings([currentGPS.latitude, currentGPS.longitude]);
      }
    });
  }

  $("recenterBtn").addEventListener("click", () => {
    if (currentGPS && currentGPS.latitude) {
      mainMap.setView([currentGPS.latitude, currentGPS.longitude], 14);
      mainMap._userMoved = false;
    }
  });

  // Map Recenter on user interaction
  mainMap.on("movestart", () => { mainMap._userMoved = true; });

  // Quick City Focus Pills
  document.querySelectorAll(".city-pill").forEach(pill => {
    pill.addEventListener("click", () => {
      focusOnCity(pill.dataset.city);
    });
  });

  // City Selector in Topbar
  $("citySelect").addEventListener("change", e => {
    focusOnCity(e.target.value);
  });

  // Hotspot City Filter Buttons
  document.querySelectorAll(".city-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      focusOnCity(btn.dataset.city);
    });
  });

  // Hotspots Heatmap vs Pins Toggle
  let showHeatmap = false;
  $("btnShowPins").addEventListener("click", () => {
    $("btnShowPins").classList.add("active");
    $("btnShowHeatmap").classList.remove("active");
    showHeatmap = false;
    renderHotspotDedicatedMap();
  });

  $("btnShowHeatmap").addEventListener("click", () => {
    $("btnShowHeatmap").classList.add("active");
    $("btnShowPins").classList.remove("active");
    showHeatmap = true;
    if (window.L && L.heatLayer && allHotspots.length) {
      hotspotClusterLayer.clearLayers();
      const heatPoints = allHotspots.map(h => [h.latitude, h.longitude, (h.score / 100)]);
      if (hotspotHeatLayer) hotspotMap.removeLayer(hotspotHeatLayer);
      hotspotHeatLayer = L.heatLayer(heatPoints, { radius: 25, blur: 15, maxZoom: 14 }).addTo(hotspotMap);
    }
  });

  // Emergency SOS Modal
  $("sosHeaderBtn").addEventListener("click", () => {
    $("sosModal").classList.add("open");
    loadEmergencyDispatchHistory();
  });

  $("closeSosBtn").addEventListener("click", () => {
    $("sosModal").classList.remove("open");
  });

  $("findHospitalsBtn").addEventListener("click", () => {
    const lat = currentGPS.latitude || 16.2340;
    const lon = currentGPS.longitude || 80.5530;
    window.open(`https://www.google.com/maps/search/emergency+hospitals/@${lat},${lon},13z`, "_blank");
  });

  initAutoAccidentCallSystem();

  // Explainable AI Studio controls
  if ($("xaiModeLiveBtn")) {
    $("xaiModeLiveBtn").addEventListener("click", () => setXAIMode("live"));
  }
  if ($("xaiModeSimBtn")) {
    $("xaiModeSimBtn").addEventListener("click", () => setXAIMode("simulator"));
  }
  if ($("xaiRefreshBtn")) {
    $("xaiRefreshBtn").addEventListener("click", () => {
      if (xaiSourceMode === "simulator") {
        runSimulation();
      } else {
        refreshDashboard();
      }
    });
  }

  // User Profile Dropdown, Account Settings & Logout
  const userMenuBtn = $("userMenuBtn");
  const userDropdown = $("userDropdown");
  if (userMenuBtn && userDropdown) {
    userMenuBtn.addEventListener("click", e => {
      e.stopPropagation();
      const isOpen = userDropdown.classList.toggle("open");
      userMenuBtn.setAttribute("aria-expanded", String(isOpen));
    });
    document.addEventListener("click", e => {
      if (!userDropdown.contains(e.target) && !userMenuBtn.contains(e.target)) {
        userDropdown.classList.remove("open");
        userMenuBtn.setAttribute("aria-expanded", "false");
      }
    });
  }

  if ($("openAccountSettingsBtn") && $("accountModal")) {
    $("openAccountSettingsBtn").addEventListener("click", () => {
      if (userDropdown) userDropdown.classList.remove("open");
      if ($("accountMsgBox")) {
        $("accountMsgBox").className = "account-msg-box";
        $("accountMsgBox").textContent = "";
      }
      $("accountModal").classList.add("open");
    });
  }
  if ($("closeAccountModalBtn") && $("accountModal")) {
    $("closeAccountModalBtn").addEventListener("click", () => {
      $("accountModal").classList.remove("open");
    });
  }

  if ($("profileUpdateForm")) {
    $("profileUpdateForm").addEventListener("submit", async e => {
      e.preventDefault();
      const box = $("accountMsgBox");
      const full_name = $("acctFullName").value.trim();
      const mobile_number = $("acctMobile").value.trim();
      try {
        const res = await fetch("/api/auth/profile", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRF-Token": getCSRFToken()
          },
          body: JSON.stringify({ full_name, mobile_number })
        });
        if (handleAuthRedirect(res)) return;
        const data = await res.json();
        if (!res.ok || !data.ok) {
          box.className = "account-msg-box err";
          box.textContent = data.error || "Could not update profile.";
          return;
        }
        box.className = "account-msg-box ok";
        box.textContent = data.message || "Profile updated.";
        if (data.user) {
          if ($("userDisplayName")) $("userDisplayName").textContent = data.user.full_name;
          if ($("userDropdownName")) $("userDropdownName").textContent = data.user.full_name;
          if ($("userAvatarInitial")) $("userAvatarInitial").textContent = data.user.full_name.slice(0, 1).toUpperCase();
        }
      } catch (err) {
        box.className = "account-msg-box err";
        box.textContent = "Network error updating profile.";
      }
    });
  }

  if ($("passwordChangeForm")) {
    $("passwordChangeForm").addEventListener("submit", async e => {
      e.preventDefault();
      const box = $("accountMsgBox");
      const current_password = $("acctCurrentPw").value;
      const new_password = $("acctNewPw").value;
      const confirm_password = $("acctConfirmPw").value;
      try {
        const res = await fetch("/api/auth/change-password", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRF-Token": getCSRFToken()
          },
          body: JSON.stringify({ current_password, new_password, confirm_password })
        });
        if (handleAuthRedirect(res)) return;
        const data = await res.json();
        if (!res.ok || !data.ok) {
          box.className = "account-msg-box err";
          box.textContent = data.error || "Could not change password.";
          return;
        }
        box.className = "account-msg-box ok";
        box.textContent = data.message || "Password updated.";
        $("passwordChangeForm").reset();
      } catch (err) {
        box.className = "account-msg-box err";
        box.textContent = "Network error changing password.";
      }
    });
  }

  if ($("logoutBtn")) {
    $("logoutBtn").addEventListener("click", async () => {
      try {
        await fetch("/api/auth/logout", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRF-Token": getCSRFToken()
          },
          body: JSON.stringify({})
        });
      } catch (e) {}
      window.location.href = "/login?logged_out=1";
    });
  }

  // Clocks (12-hour format matching topbar)
  const updateClockText = () => {
    const timeStr = new Date().toLocaleTimeString("en-US");
    $("clock").textContent = timeStr;
    $("hudClock").textContent = timeStr;
  };
  updateClockText();
  setInterval(updateClockText, 1000);

  // Initial load and periodic polling starting at Bangalore
  applyLanguageMode();
  focusOnCity("Bangalore");
  setInterval(refreshDashboard, 3000);

  // Initial simulation run
  setTimeout(runSimulation, 500);

  // Initialize Live Journey Risk Monitoring module
  initJourneyModule();
});

// ============================================================
// LIVE JOURNEY RISK MONITORING, ROUTING, HYBRID XAI & SUMMARY
// ============================================================
const journeyState = {
  origin: null,
  destination: null,
  routes: [],
  selectedRouteIndex: 0,
  segments: [],
  upcomingSegments: [],
  selectedSegmentId: null,
  markerBySegId: {},
  isPlanning: false,
  watchId: null,
  simTimer: null,
  simIdx: 0,
  isMonitoring: false,
  isSimulated: false,
  voiceEnabled: true,
  alertedMap: {},
  alertHistory: [],
  predictionHistory: [],
  shapHighlights: [],
  limeHighlights: [],
  historicalAnalytics: null,
  charts: {},
  vehMarker: null,
};

function tierColor(tier) {
  const t = String(tier || "").toUpperCase();
  if (t === "CRITICAL") return "#ef4444"; // Red
  if (t === "HIGH") return "#f97316";     // Orange
  if (t === "MODERATE") return "#eab308"; // Yellow
  return "#10b981";                       // Green
}

async function initJourneyModule() {
  if (!$("journeyPlanForm")) return;

  // Fetch macro historical analytics from 20,000 Indian road accident records
  try {
    const res = await fetch("/api/journey/analytics");
    if (!handleAuthRedirect(res) && res.ok) {
      const json = await res.json();
      journeyState.historicalAnalytics = json.historical_analytics;
      renderJourneyHistoricalCharts(journeyState.historicalAnalytics);
    }
  } catch (e) {}

  async function requestJourneyGPS() {
    if (isLocatingJourneyGps) return;
    const gpsBtn = $("jUseGpsBtn");
    const gpsCheck = $("jUseGpsCheck");
    const originInput = $("jOrigin");
    const typedOrigin = originInput ? originInput.value.trim() : "";

    const resetGpsButton = () => {
      isLocatingJourneyGps = false;
      if (gpsBtn) {
        gpsBtn.disabled = false;
        gpsBtn.textContent = "📍 My GPS";
      }
    };

    const fallbackSilently = async () => {
      gpsFixReceived = false;
      if (gpsCheck) gpsCheck.checked = false;
      if (typedOrigin) {
        // Silently fall back to the typed city
        setGpsStatusState("GPS Unavailable");
        return;
      }
      const approx = await tryIpApproximateLocation();
      if (approx) {
        currentGPS.latitude = approx.latitude;
        currentGPS.longitude = approx.longitude;
        currentGPS.city = approx.city;
        if (originInput) originInput.value = `${approx.latitude.toFixed(5)}, ${approx.longitude.toFixed(5)}`;
        setGpsStatusState("Approximate");
        showToast("GPS unavailable — using Approximate IP location.", "warning");
      } else {
        if (originInput && selectedCity) originInput.value = selectedCity;
        setGpsStatusState("GPS Unavailable");
      }
    };

    if (!navigator.geolocation) {
      resetGpsButton();
      await fallbackSilently();
      return;
    }

    isLocatingJourneyGps = true;
    if (gpsBtn) {
      gpsBtn.disabled = true;
      gpsBtn.textContent = "Locating...";
    }

    navigator.geolocation.getCurrentPosition(
      pos => {
        resetGpsButton();
        gpsFixReceived = true;
        const lat = pos.coords.latitude.toFixed(5);
        const lon = pos.coords.longitude.toFixed(5);
        currentGPS.latitude = pos.coords.latitude;
        currentGPS.longitude = pos.coords.longitude;
        currentGPS.accuracy = pos.coords.accuracy;
        if (originInput) originInput.value = `${lat}, ${lon}`;
        if (gpsCheck) gpsCheck.checked = true;
        setGpsStatusState("GPS Live");
        showToast("GPS Live: starting location updated.", "success");
      },
      async err => {
        console.warn("Journey GPS error:", err.message);
        resetGpsButton();
        await fallbackSilently();
      },
      GEO_OPTIONS
    );
  }

  $("jUseGpsBtn").addEventListener("click", requestJourneyGPS);

  if ($("jUseGpsCheck")) {
    $("jUseGpsCheck").addEventListener("change", e => {
      if (e.target.checked) {
        requestJourneyGPS();
      } else if (!gpsFixReceived) {
        setGpsStatusState("Manual Location");
      }
    });
  }

  if ($("jOrigin")) {
    $("jOrigin").addEventListener("input", () => {
      if ($("jUseGpsCheck") && !$("jUseGpsCheck").checked) {
        setGpsStatusState("Manual Location");
      }
    });
  }

  $("journeyPlanForm").addEventListener("submit", async e => {
    e.preventDefault();
    await planJourneyRoute();
  });

  $("jStartGpsBtn").addEventListener("click", startRealJourneyGPS);
  $("jSimDriveBtn").addEventListener("click", startSimulatedJourney);
  $("jStopMonitorBtn").addEventListener("click", stopJourneyMonitoring);
  $("jRecalcBtn").addEventListener("click", () => {
    if (journeyState.origin && journeyState.destination) {
      planJourneyRoute();
    }
  });

  $("jVoiceMuteBtn").addEventListener("click", () => {
    journeyState.voiceEnabled = !journeyState.voiceEnabled;
    $("jVoiceMuteBtn").classList.toggle("active", journeyState.voiceEnabled);
    $("jVoiceMuteBtn").textContent = journeyState.voiceEnabled ? "🔊 Voice Alerts: ON" : "🔇 Voice Alerts: MUTED";
  });

  ["jFilterSearch", "jFilterRoad", "jFilterWeather", "jFilterRisk"].forEach(id => {
    const el = $(id);
    if (el) el.addEventListener("input", renderUpcomingHazardsList);
  });

  $("jCompleteSummaryBtn").addEventListener("click", openJourneySummary);
  if ($("closeJourneySummaryBtn")) {
    $("closeJourneySummaryBtn").addEventListener("click", () => $("journeySummaryModal").classList.remove("open"));
  }
  if ($("jPrintPdfBtn")) {
    $("jPrintPdfBtn").addEventListener("click", () => window.print());
  }
}

async function runDemoTour() {
  const journeyNav = document.querySelector('.nav[data-tab="journey"]');
  if (journeyNav) journeyNav.click();

  if ($("jUseGpsCheck")) $("jUseGpsCheck").checked = false;
  if ($("jOrigin")) $("jOrigin").value = "Bangalore";
  if ($("jDestination")) $("jDestination").value = "Mysore";
  if ($("jVehicleType")) $("jVehicleType").value = "car";
  if ($("jStartTime")) $("jStartTime").value = "18:00";

  showToast("Demo Tour: Analyzing Bangalore → Mysore corridor with Hybrid GNN–Transformer...", "info", 4000);
  await planJourneyRoute();

  const mapPanel = document.querySelector(".j-map-panel");
  if (mapPanel) mapPanel.scrollIntoView({ behavior: "smooth", block: "center" });

  if (journeyState.segments.length) {
    const firstCurve = journeyState.segments.find(s => s.curve_severity >= 2) || journeyState.segments[0];
    explainJourneySegment(firstCurve);
    speakAlert(
      `Demo tour ready. ${journeyState.segments.length} route segments analyzed from Bangalore to Mysore.`,
      `డెమో టూర్ సిద్ధంగా ఉంది. బెంగళూరు నుండి మైసూరు వరకు ${journeyState.segments.length} రహదారి విభాగాలు విశ్లేషించబడ్డాయి.`
    );
  }
}

async function planJourneyRoute() {
  if (journeyState.isPlanning) return;
  journeyState.isPlanning = true;
  stopJourneyMonitoring();
  const btn = $("jPlanBtn");
  btn.disabled = true;
  btn.textContent = "Analyzing Route & GNN+TF...";

  const useGps = $("jUseGpsCheck").checked && gpsFixReceived && currentGPS && currentGPS.latitude;
  const payload = {
    origin: $("jOrigin").value.trim(),
    destination: $("jDestination").value.trim(),
    use_gps_origin: Boolean(useGps),
    gps_lat: currentGPS ? currentGPS.latitude : null,
    gps_lon: currentGPS ? currentGPS.longitude : null,
    vehicle_type: $("jVehicleType").value,
    start_time: $("jStartTime").value,
  };

  try {
    const res = await fetch("/api/journey/plan", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-CSRF-Token": getCSRFToken(),
      },
      body: JSON.stringify(payload),
    });
    if (handleAuthRedirect(res)) return;
    const data = await res.json();
    if (!res.ok || !data.ok) {
      showToast(data.error || "Unable to plan journey.", "error");
      return;
    }

    journeyState.origin = data.origin;
    journeyState.destination = data.destination;
    journeyState.routes = data.routes || [];
    journeyState.selectedRouteIndex = data.selected_route_index || 0;
    journeyState.alertedMap = {};
    journeyState.alertHistory = [];
    journeyState.predictionHistory = [];
    journeyState.shapHighlights = [];
    journeyState.limeHighlights = [];

    if ($("jLiveWeather") && data.weather) {
      $("jLiveWeather").textContent = `${data.weather.condition} • ${Number(data.weather.temperature).toFixed(0)}°C`;
    }

    renderJourneyRoutePills();
    selectJourneyRoute(journeyState.selectedRouteIndex);
  } catch (err) {
    showToast("Error communicating with Hybrid GNN–Transformer routing service.", "error");
  } finally {
    journeyState.isPlanning = false;
    btn.disabled = false;
    btn.textContent = "🧭 Analyze Journey Route";
  }
}

function renderJourneyRoutePills() {
  const bar = $("journeyRoutesBar");
  const wrap = $("journeyRoutePills");
  if (!bar || !wrap) return;
  if (!journeyState.routes.length) {
    bar.style.display = "none";
    return;
  }
  bar.style.display = "flex";
  wrap.innerHTML = journeyState.routes.map((rt, idx) => `
    <button type="button" class="j-route-pill ${idx === journeyState.selectedRouteIndex ? "active" : ""}" data-ridx="${idx}">
      ${esc(rt.route_name)} • ${rt.distance_km} km • ${Math.round(rt.duration_min)} min • Avg Risk ${rt.avg_risk_score}%
      ${rt.is_ai_safest ? " ⭐ AI SAFEST" : ""}
    </button>
  `).join("");

  wrap.querySelectorAll(".j-route-pill").forEach(btn => {
    btn.addEventListener("click", () => selectJourneyRoute(Number(btn.dataset.ridx)));
  });
}

function selectJourneyRoute(idx) {
  journeyState.selectedRouteIndex = idx;
  const route = journeyState.routes[idx];
  if (!route) return;

  document.querySelectorAll(".j-route-pill").forEach(b => {
    b.classList.toggle("active", Number(b.dataset.ridx) === idx);
  });

  journeyState.segments = route.segments || [];
  journeyState.upcomingSegments = [...journeyState.segments];

  if ($("jRemainingKm")) $("jRemainingKm").textContent = `${route.distance_km} km`;
  if ($("jEtaMin")) $("jEtaMin").textContent = `${Math.round(route.duration_min)} min`;
  if ($("jMapSummaryChip")) $("jMapSummaryChip").textContent = `${journeyState.segments.length} Segments • Avg ${route.avg_risk_score}%`;
  const srcBadge = $("jMapSourceBadge");
  if (srcBadge) {
    const isOsrm = route.source === "osrm_live";
    srcBadge.textContent = isOsrm ? "OSRM" : "FALLBACK";
    srcBadge.classList.toggle("fallback", !isOsrm);
  }

  renderJourneyMap(route);
  renderUpcomingHazardsList();
  renderJourneyLiveCharts(journeyState.segments);

  // Select the first/closest segment by default so the top card & map are synced
  if (journeyState.segments.length) {
    explainJourneySegment(journeyState.segments[0]);
  }
}

function renderJourneyMap(route) {
  if (!window.journeyMap || !window.journeyLayerGroup) return;
  window.journeyLayerGroup.clearLayers();
  journeyState.vehMarker = null;
  journeyState.markerBySegId = {};

  const pts = route.waypoints || [];
  if (pts.length >= 2) {
    L.polyline(pts, { color: "#00f2fe", weight: 5, opacity: 0.85 }).addTo(window.journeyLayerGroup);
    window.journeyMap.fitBounds(pts, { padding: [35, 35] });
  }

  if (journeyState.origin) {
    L.marker([journeyState.origin.latitude, journeyState.origin.longitude], {
      icon: createPinIcon("LOW", false),
    }).bindPopup(`<b>START:</b> ${esc(journeyState.origin.label)}`).addTo(window.journeyLayerGroup);
  }
  if (journeyState.destination) {
    L.marker([journeyState.destination.latitude, journeyState.destination.longitude], {
      icon: createPinIcon("HIGH", false),
    }).bindPopup(`<b>DESTINATION:</b> ${esc(journeyState.destination.label)}`).addTo(window.journeyLayerGroup);
  }

  (route.segments || []).forEach(seg => {
    const color = tierColor(seg.risk_tier);
    const marker = L.circleMarker([seg.latitude, seg.longitude], {
      radius: seg.risk_tier === "CRITICAL" ? 10 : seg.risk_tier === "HIGH" ? 8 : 7,
      fillColor: color,
      color: "#ffffff",
      weight: 2,
      fillOpacity: 0.92,
    }).addTo(window.journeyLayerGroup);

    marker.bindPopup(`
      <div style="font-family:'Plus Jakarta Sans',sans-serif; min-width:210px;">
        <b style="color:${color};">${esc(seg.risk_classification)} (${Math.round(Number(seg.predicted_risk_score))}%)</b><br>
        <strong>${esc(seg.name)}</strong><br>
        <small>Geometry: ${esc(seg.curve_classification)} (${seg.turning_angle_deg}°)</small><br>
        <small>Width: ${esc(seg.road_width_label)}</small><br>
        <small>Weather: ${esc(seg.weather_condition)} • Surface: ${esc(seg.road_surface)}</small><br>
        <small>History: ${seg.historical_accident_count} crashes in 12km</small>
      </div>
    `);
    marker.on("click", () => {
      explainJourneySegment(seg);
      const cardEl = document.querySelector(`.j-hazard-card[data-segid="${CSS.escape(seg.segment_id)}"]`);
      if (cardEl) cardEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
    journeyState.markerBySegId[seg.segment_id] = marker;
  });
}

function formatSegmentDistKm(val) {
  const n = Number(val || 0);
  if (n === 0) return "0 km";
  return `${Number(n.toFixed(2))} km`;
}

function renderUpcomingHazardsList() {
  const container = $("jUpcomingList");
  if (!container) return;

  const q = ($("jFilterSearch")?.value || "").trim().toLowerCase();
  const rType = ($("jFilterRoad")?.value || "").toLowerCase();
  const wType = ($("jFilterWeather")?.value || "").toLowerCase();
  const riskF = ($("jFilterRisk")?.value || "").toUpperCase();

  let list = [...(journeyState.upcomingSegments || [])];
  list.sort((a, b) => (a.distance_from_vehicle_km ?? 999) - (b.distance_from_vehicle_km ?? 999));

  list = list.filter(seg => {
    if (q && !`${seg.name} ${seg.curve_classification} ${seg.road_surface} ${seg.road_type}`.toLowerCase().includes(q)) return false;
    if (rType && String(seg.road_type || "").toLowerCase() !== rType) return false;
    if (wType && !String(seg.weather_condition || "").toLowerCase().includes(wType)) return false;
    if (riskF && String(seg.risk_tier || "").toUpperCase() !== riskF) return false;
    return true;
  });

  if (!list.length) {
    container.innerHTML = `<div style="color:#849bbb; padding:20px; text-align:center;">No road segments match the selected filters.</div>`;
    return;
  }

  container.innerHTML = list.map(seg => {
    const col = tierColor(seg.risk_tier);
    const selCls = seg.segment_id === journeyState.selectedSegmentId ? "selected" : "";
    const riskPct = Math.round(Number(seg.predicted_risk_score || 0));
    const lanes = Number(seg.lanes || 2);
    return `
      <div class="j-hazard-card tier-${esc(seg.risk_tier)} ${selCls}" data-segid="${esc(seg.segment_id)}">
        <div class="j-hazard-top">
          <strong>${esc(seg.name)}</strong>
          <span class="j-risk-tag" style="background:${col};">${esc(seg.risk_classification)} (${riskPct}%)</span>
        </div>
        <div class="j-hazard-specs">
          <span class="j-spec-chip">🏷️ ${formatSegmentDistKm(seg.distance_from_vehicle_km)}</span>
          <span class="j-spec-chip">🛣️ ${esc(seg.road_type)} (${lanes}L)</span>
          <span class="j-spec-chip">🌤️ ${esc(seg.weather_condition || "Clear")}</span>
        </div>
      </div>
    `;
  }).join("");

  container.querySelectorAll(".j-hazard-card").forEach(card => {
    card.addEventListener("click", () => {
      const seg = journeyState.upcomingSegments.find(s => s.segment_id === card.dataset.segid)
        || journeyState.segments.find(s => s.segment_id === card.dataset.segid);
      if (seg) {
        if (window.journeyMap) window.journeyMap.setView([seg.latitude, seg.longitude], 13);
        const mk = journeyState.markerBySegId[seg.segment_id];
        if (mk) mk.openPopup();
        explainJourneySegment(seg);
      }
    });
  });
}

function renderSegmentPrecautions(seg) {
  const listEl = $("jSegmentPrecautions");
  if (!listEl) return;
  const items = seg.precautions || [];
  const teRisk = TE_RISK_MAP[seg.risk_classification] || "";
  const teLine = (bilingualMode && teRisk)
    ? `<li class="j-seg-te">🌐 తెలుగు సూచన (${esc(teRisk)}): మలుపులు మరియు జంక్షన్ల వద్ద వేగాన్ని తగ్గించి జాగ్రత్తగా ప్రయాణించండి.</li>`
    : "";
  listEl.innerHTML = items.map(p => `<li>${esc(p)}</li>`).join("") + teLine;
}

async function explainJourneySegment(seg) {
  if (!seg) return;
  journeyState.selectedSegmentId = seg.segment_id;
  document.querySelectorAll("#jUpcomingList .j-hazard-card").forEach(card => {
    card.classList.toggle("selected", card.dataset.segid === seg.segment_id);
  });

  $("jExplainTargetSub").textContent = `${seg.name} • ${seg.curve_classification} • Distance ${formatSegmentDistKm(seg.distance_from_vehicle_km)}`;
  $("jExplainRiskBadge").textContent = `${seg.risk_classification} (${Math.round(Number(seg.predicted_risk_score))}%)`;
  $("jExplainRiskBadge").style.background = tierColor(seg.risk_tier);
  $("jExplainRiskBadge").style.color = "#031122";

  $("jExplainMeta").innerHTML = `
    <span class="j-spec-chip">🛣️ ${esc(seg.road_width_label)}</span>
    <span class="j-spec-chip">↪️ Turn ${seg.turning_angle_deg}° (${esc(seg.turn_direction)})</span>
    <span class="j-spec-chip">🌦️ Live Weather: ${esc(seg.weather_condition)}, ${seg.weather_temp_c}°C, Vis ${seg.weather_visibility_km} km</span>
    <span class="j-spec-chip">🧱 Surface: ${esc(seg.road_surface)}</span>
    <span class="j-spec-chip">⏰ ${esc(seg.time_pattern_summary)}</span>
  `;

  renderSegmentPrecautions(seg);

  try {
    const res = await fetch("/api/journey/explain", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-CSRF-Token": getCSRFToken(),
      },
      body: JSON.stringify({ segment: seg }),
    });
    if (handleAuthRedirect(res) || !res.ok) return;
    const data = await res.json();
    if (!data.ok) return;

    const sh = data.shap;
    const lm = data.lime;

    $("jShapBase").textContent = `${(sh.base_prediction * 100).toFixed(1)}%`;
    $("jShapFinal").textContent = `${(sh.final_prediction * 100).toFixed(1)}%`;
    $("jShapGcn").textContent = `${sh.gcn_spatial_contribution >= 0 ? "+" : ""}${sh.gcn_spatial_contribution.toFixed(4)}`;
    $("jShapTf").textContent = `${sh.transformer_temporal_contribution >= 0 ? "+" : ""}${sh.transformer_temporal_contribution.toFixed(4)}`;
    $("jShapNarrative").textContent = sh.narrative;

    $("jLimeR2").textContent = Number(lm.local_fidelity_r2).toFixed(3);
    $("jLimeClass").textContent = lm.predicted_class;

    renderBars("jShapBars", sh.contributions, true);
    renderBars("jLimeBars", lm.items, false);
    renderExplainBarChart("jShapChart", sh.contributions, "SHAP Contribution");
    renderExplainBarChart("jLimeChart", lm.items.slice(0, 7), "LIME Weight");

    // Store highlights for Journey Summary Report
    journeyState.shapHighlights = [
      {
        segment: seg.name,
        risk: seg.risk_classification,
        narrative: sh.narrative,
        top_factors: sh.contributions.slice(0, 4),
      },
      ...journeyState.shapHighlights.filter(x => x.segment !== seg.name),
    ].slice(0, 4);

    journeyState.limeHighlights = [
      {
        segment: seg.name,
        fidelity_r2: lm.local_fidelity_r2,
        top_weights: lm.items.slice(0, 5),
      },
      ...journeyState.limeHighlights.filter(x => x.segment !== seg.name),
    ].slice(0, 4);
  } catch (e) {}
}

function renderExplainBarChart(canvasId, items, labelTitle) {
  const ctx = $(canvasId);
  if (!ctx || !window.Chart || !items || !items.length) return;
  if (journeyState.charts[canvasId]) journeyState.charts[canvasId].destroy();

  const labels = items.map(i => i.feature.length > 28 ? i.feature.slice(0, 28) + "…" : i.feature);
  const vals = items.map(i => Number(i.value));
  const colors = vals.map(v => v >= 0 ? "#ef4444" : "#10b981");

  journeyState.charts[canvasId] = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [{ label: labelTitle, data: vals, backgroundColor: colors, borderRadius: 4 }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#94a3b8", font: { size: 9 } }, grid: { color: "rgba(255,255,255,0.06)" } },
        y: { ticks: { color: "#cbd5e1", font: { size: 9 } }, grid: { display: false } },
      },
    },
  });
}

function startRealJourneyGPS() {
  if (!journeyState.routes.length) {
    showToast("Please plan a journey route first.", "warning");
    return;
  }
  if (!navigator.geolocation) {
    gpsFixReceived = false;
    setGpsStatusState("GPS Unavailable");
    showToast("Device geolocation is unsupported in this browser. Use 'Simulate Journey (Demo)' instead.", "warning");
    return;
  }
  stopJourneyMonitoring();
  journeyState.isMonitoring = true;
  journeyState.isSimulated = false;
  const startBtn = $("jStartGpsBtn");
  if (startBtn) {
    startBtn.disabled = true;
    startBtn.textContent = "Locating...";
  }

  let receivedFirstFix = false;
  journeyState.watchId = navigator.geolocation.watchPosition(
    pos => {
      if (!receivedFirstFix) {
        receivedFirstFix = true;
        if (startBtn) {
          startBtn.disabled = false;
          startBtn.textContent = "📡 GPS Monitor Active";
          startBtn.classList.add("active");
        }
      }
      gpsFixReceived = true;
      updateTelemetryBadge(false, true);
      const spdKmh = pos.coords.speed != null ? pos.coords.speed * 3.6 : 45.0;
      sendMonitorTick(pos.coords.latitude, pos.coords.longitude, spdKmh, pos.coords.heading || 0, false);
    },
    err => {
      gpsFixReceived = false;
      if (startBtn) {
        startBtn.disabled = false;
        startBtn.textContent = "📡 Start Real GPS Monitor";
        startBtn.classList.remove("active");
      }
      stopJourneyMonitoring();
      setGpsStatusState("GPS Unavailable");
      showToast("GPS unavailable — falling back to manual location.", "warning");
      console.warn("Journey watchPosition error:", err.message);
    },
    GEO_OPTIONS
  );
}

function startSimulatedJourney() {
  const rt = journeyState.routes[journeyState.selectedRouteIndex];
  if (!rt || !rt.waypoints || rt.waypoints.length < 2) {
    showToast("Please analyze a journey route first.", "warning");
    return;
  }
  stopJourneyMonitoring();
  journeyState.isMonitoring = true;
  journeyState.isSimulated = true;
  journeyState.simIdx = 0;
  updateTelemetryBadge(true, true);

  const pts = rt.waypoints;
  const stride = Math.max(1, Math.floor(pts.length / 35));

  journeyState.simTimer = setInterval(() => {
    if (journeyState.simIdx >= pts.length) {
      stopJourneyMonitoring();
      openJourneySummary();
      return;
    }
    const pt = pts[journeyState.simIdx];
    const nextPt = pts[Math.min(pts.length - 1, journeyState.simIdx + 1)];
    const hdg = Math.atan2(nextPt[1] - pt[1], nextPt[0] - pt[0]) * 180 / Math.PI;
    sendMonitorTick(pt[0], pt[1], 52.0, (hdg + 360) % 360, true);
    journeyState.simIdx += stride;
  }, 1400);
}

function stopJourneyMonitoring() {
  journeyState.isMonitoring = false;
  journeyState.isSimulated = false;
  if (journeyState.watchId !== null && navigator.geolocation) {
    navigator.geolocation.clearWatch(journeyState.watchId);
    journeyState.watchId = null;
  }
  if (journeyState.simTimer) {
    clearInterval(journeyState.simTimer);
    journeyState.simTimer = null;
  }
  const startBtn = $("jStartGpsBtn");
  if (startBtn) {
    startBtn.disabled = false;
    startBtn.textContent = "📡 Start Real GPS Monitor";
    startBtn.classList.remove("active");
  }
  updateTelemetryBadge(false, false);
}

function updateTelemetryBadge(isSim, active) {
  const badge = $("journeyTelemetryBadge");
  const srcTag = $("jGpsSourceTag");
  if (!badge) return;
  badge.classList.remove("live-gps", "sim-demo", "gps-unavailable", "gps-approx");
  if (isSim && active) {
    badge.textContent = "🧪 SIMULATED JOURNEY (DEMO — NOT REAL GPS)";
    badge.classList.add("sim-demo");
    if (srcTag) srcTag.textContent = "Simulated Demo";
    return;
  }
  if (active && gpsFixReceived) {
    setGpsStatusState("GPS Live");
    return;
  }
  setGpsStatusState(gpsFixReceived ? "GPS Live" : gpsStatusLabel || "Manual Location");
}

async function sendMonitorTick(lat, lon, speedKmh, heading, isSimulated) {
  const route = journeyState.routes[journeyState.selectedRouteIndex];
  if (!route) return;

  if (!isSimulated) {
    checkSpeedDropAccident(speedKmh, lat, lon);
  }

  if (window.journeyMap && window.journeyLayerGroup) {
    if (!journeyState.vehMarker) {
      journeyState.vehMarker = L.marker([lat, lon], { icon: createPinIcon("USER", true), zIndexOffset: 1000 })
        .addTo(window.journeyLayerGroup);
    } else {
      journeyState.vehMarker.setLatLng([lat, lon]);
    }
    journeyState.vehMarker.bindPopup(
      isSimulated
        ? `<b>🧪 SIMULATED VEHICLE (DEMO)</b><br>${lat.toFixed(5)}, ${lon.toFixed(5)}`
        : `<b>📡 REAL VEHICLE GPS</b><br>${lat.toFixed(5)}, ${lon.toFixed(5)}<br>${Math.round(speedKmh)} km/h`
    );
  }

  try {
    const res = await fetch("/api/journey/monitor", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-CSRF-Token": getCSRFToken(),
      },
      body: JSON.stringify({
        latitude: lat,
        longitude: lon,
        speed_kmh: speedKmh,
        heading,
        is_simulated: isSimulated,
        segments: journeyState.segments,
        waypoints: route.waypoints,
        destination: journeyState.destination,
        auto_reroute: !isSimulated,
        vehicle_type: $("jVehicleType")?.value || "car",
        alert_config: {
          ahead_km: 4.0,
          warn_2km: Number($("jAlert2km")?.value || 2.0),
          warn_1km: Number($("jAlert1km")?.value || 1.0),
          immediate_km: Number($("jAlertImmKm")?.value || 0.45),
        },
      }),
    });
    if (handleAuthRedirect(res) || !res.ok) return;
    const data = await res.json();
    if (!data.ok) return;

    if (data.recalculated_route) {
      journeyState.routes[journeyState.selectedRouteIndex] = {
        ...journeyState.routes[journeyState.selectedRouteIndex],
        ...data.recalculated_route,
      };
      journeyState.segments = data.recalculated_route.segments || [];
      renderJourneyMap(journeyState.routes[journeyState.selectedRouteIndex]);
    }

    const mon = data.monitoring;
    journeyState.upcomingSegments = mon.upcoming_hazards || journeyState.segments;
    renderUpcomingHazardsList();

    $("jProgressPct").textContent = `${mon.route_progress_pct}%`;
    $("jRemainingKm").textContent = `${mon.remaining_km} km`;
    $("jEtaMin").textContent = `${Math.round(mon.eta_remaining_min)} min`;
    $("jDeviationKm").textContent = `${mon.deviation_km} km${mon.route_deviated ? " (Off Route)" : ""}`;
    $("jProgressBar").style.width = `${mon.route_progress_pct}%`;

    if (data.weather && $("jLiveWeather")) {
      $("jLiveWeather").textContent = `${data.weather.condition} • ${Number(data.weather.temperature).toFixed(0)}°C`;
    }

    if (mon.nearest_hazard) {
      journeyState.predictionHistory.push({
        time: new Date().toLocaleTimeString(),
        segment: mon.nearest_hazard.name,
        distance_km: mon.nearest_hazard.distance_from_vehicle_km,
        risk: mon.nearest_hazard.risk_classification,
        score: mon.nearest_hazard.predicted_risk_score,
      });
    }

    processDistanceAlerts(mon.active_alerts || []);
  } catch (e) {}
}

function processDistanceAlerts(alerts) {
  const banner = $("jActiveAlertBanner");
  const title = $("jAlertTitle");
  const sub = $("jAlertSub");
  const chip = $("jAlertSeverityChip");

  if (!alerts.length) {
    banner.className = "journey-active-alert";
    title.textContent = "Monitoring route segments ahead — no immediate hazards within configured alert threshold.";
    sub.textContent = "Note: Distance warnings assist situational awareness and do not guarantee collision avoidance.";
    chip.textContent = "CLEAR";
    return;
  }

  const top = alerts[0];
  banner.className = `journey-active-alert sev-${top.severity}`;
  title.textContent = `${top.category}: ${top.hazard_name} (${top.distance_km} km) — ${top.risk_classification} (${top.risk_score}%)`;
  sub.textContent = `Factors: ${top.contributing_factors.join(" • ") || "Geometry & traffic"} | Precaution: ${top.recommended_precaution}`;
  chip.textContent = top.severity;

  // Deduplicate repeated alerts for same segment unless severity/risk escalates
  const prevSev = journeyState.alertedMap[top.segment_id];
  const rank = { INFO: 1, MODERATE: 2, HIGH: 3, CRITICAL: 4 };
  if (!prevSev || rank[top.severity] > rank[prevSev]) {
    journeyState.alertedMap[top.segment_id] = top.severity;
    const entry = `[${new Date().toLocaleTimeString()}] ${top.category} — ${top.hazard_name} (${top.risk_classification}): ${top.recommended_precaution}`;
    journeyState.alertHistory.unshift(entry);
    $("jAlertHistoryList").innerHTML = journeyState.alertHistory.slice(0, 12).map(x => `<li>${esc(x)}</li>`).join("");

    if (journeyState.voiceEnabled) {
      speakAlert(`${top.category}. ${top.hazard_name}, ${top.risk_classification}. ${top.recommended_precaution}`);
    }
  }
}

function renderJourneyLiveCharts(segments) {
  if (!window.Chart || !segments || !segments.length) return;

  if (journeyState.charts.jDistRiskChart) journeyState.charts.jDistRiskChart.destroy();
  journeyState.charts.jDistRiskChart = new Chart($("jDistRiskChart"), {
    type: "line",
    data: {
      labels: segments.map(s => `${s.route_km} km`),
      datasets: [{
        label: "Predicted Risk % (Hybrid Model)",
        data: segments.map(s => s.predicted_risk_score),
        borderColor: "#00f2fe",
        backgroundColor: "rgba(0, 242, 254, 0.14)",
        fill: true,
        tension: 0.3,
        pointBackgroundColor: segments.map(s => tierColor(s.risk_tier)),
        pointRadius: 5,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#94a3b8", font: { size: 9 } }, grid: { display: false } },
        y: { min: 0, max: 100, ticks: { color: "#94a3b8" }, grid: { color: "rgba(255,255,255,0.06)" } },
      },
    },
  });

  const counts = { LOW: 0, MODERATE: 0, HIGH: 0, CRITICAL: 0 };
  segments.forEach(s => { counts[s.risk_tier] = (counts[s.risk_tier] || 0) + 1; });
  if (journeyState.charts.jSegDistChart) journeyState.charts.jSegDistChart.destroy();
  journeyState.charts.jSegDistChart = new Chart($("jSegDistChart"), {
    type: "doughnut",
    data: {
      labels: ["Low Risk", "Moderate Risk", "High Risk", "Critical Risk"],
      datasets: [{
        data: [counts.LOW, counts.MODERATE, counts.HIGH, counts.CRITICAL],
        backgroundColor: ["#10b981", "#eab308", "#f97316", "#ef4444"],
        borderColor: "#060d1c",
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "right", labels: { color: "#cbd5e1", font: { size: 10 } } } },
    },
  });
}

function renderJourneyHistoricalCharts(stats) {
  if (!window.Chart || !stats) return;

  if (journeyState.charts.jNarrowWideChart && stats.narrow_vs_wide) {
    journeyState.charts.jNarrowWideChart.destroy();
  }
  if (stats.narrow_vs_wide && $("jNarrowWideChart")) {
    journeyState.charts.jNarrowWideChart = new Chart($("jNarrowWideChart"), {
      type: "bar",
      data: {
        labels: stats.narrow_vs_wide.map(x => x.category),
        datasets: [
          { label: "Avg Risk %", data: stats.narrow_vs_wide.map(x => x.avg_risk_pct), backgroundColor: "#00f2fe" },
          { label: "High Risk Share %", data: stats.narrow_vs_wide.map(x => x.high_risk_pct), backgroundColor: "#f97316" },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: "#cbd5e1", font: { size: 9 } } } },
        scales: {
          x: { ticks: { color: "#cbd5e1", font: { size: 9 } }, grid: { display: false } },
          y: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(255,255,255,0.06)" } },
        },
      },
    });
  }

  if (journeyState.charts.jGeomWeatherChart) journeyState.charts.jGeomWeatherChart.destroy();
  if ($("jGeomWeatherChart")) {
    const gwLabels = [
      ...(stats.road_type_stats || []).map(x => x.road_type),
      ...(stats.weather_stats || []).map(x => x.weather),
    ];
    const gwData = [
      ...(stats.road_type_stats || []).map(x => x.avg_risk_pct),
      ...(stats.weather_stats || []).map(x => x.avg_risk_pct),
    ];
    journeyState.charts.jGeomWeatherChart = new Chart($("jGeomWeatherChart"), {
      type: "bar",
      data: {
        labels: gwLabels,
        datasets: [{
          label: "Historical Avg Risk %",
          data: gwData,
          backgroundColor: ["#3b82f6", "#8b5cf6", "#06b6d4", "#10b981", "#f59e0b", "#ef4444"],
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { color: "#cbd5e1", font: { size: 9 } }, grid: { display: false } },
          y: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(255,255,255,0.06)" } },
        },
      },
    });
  }

  if (stats.time_comparison && $("jTimeCompareBadges")) {
    const tc = stats.time_comparison;
    $("jTimeCompareBadges").innerHTML = `
      <span class="j-time-pill">🌅 Morning Peak (${tc.morning_peak.window}): <b>${tc.morning_peak.count}</b> cases (${tc.morning_peak.avg_risk_pct}% avg risk)</span>
      <span class="j-time-pill">🌆 Evening Peak (${tc.evening_peak.window}): <b>${tc.evening_peak.count}</b> cases (${tc.evening_peak.avg_risk_pct}% avg risk)</span>
      <span class="j-time-pill">🕕 6 PM Window (${tc.six_pm.window}): <b>${tc.six_pm.count}</b> cases (${tc.six_pm.avg_risk_pct}% avg risk)</span>
      <span class="j-time-pill">🌙 Night (${tc.night.window}): <b>${tc.night.count}</b> cases (${tc.night.avg_risk_pct}% avg risk)</span>
    `;
  }

  if (journeyState.charts.jHourlyHistChart) journeyState.charts.jHourlyHistChart.destroy();
  if (stats.hourly_stats && $("jHourlyHistChart")) {
    journeyState.charts.jHourlyHistChart = new Chart($("jHourlyHistChart"), {
      type: "bar",
      data: {
        labels: stats.hourly_stats.map(x => x.label),
        datasets: [{
          label: "Historical Accidents",
          data: stats.hourly_stats.map(x => x.count),
          backgroundColor: stats.hourly_stats.map(x => x.avg_risk_pct >= 55 ? "#ef4444" : "#38bdf8"),
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { color: "#cbd5e1", font: { size: 9 } }, grid: { display: false } },
          y: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(255,255,255,0.06)" } },
        },
      },
    });
  }
}

async function openJourneySummary() {
  const route = journeyState.routes[journeyState.selectedRouteIndex];
  if (!route) {
    showToast("Analyze a journey route first to generate a Journey Summary Report.", "warning");
    return;
  }

  try {
    const res = await fetch("/api/journey/summary", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-CSRF-Token": getCSRFToken(),
      },
      body: JSON.stringify({
        origin_label: journeyState.origin?.label || $("jOrigin").value,
        destination_label: journeyState.destination?.label || $("jDestination").value,
        total_distance_km: route.distance_km,
        duration_min: route.duration_min,
        segments: journeyState.segments,
        prediction_history: journeyState.predictionHistory,
        shap_highlights: journeyState.shapHighlights,
        lime_highlights: journeyState.limeHighlights,
      }),
    });
    if (handleAuthRedirect(res) || !res.ok) return;
    const data = await res.json();
    const s = data.summary;

    $("journeySummaryBody").innerHTML = `
      <div class="jsum-grid">
        <div class="jsum-stat"><span>TOTAL DISTANCE</span><strong>${s.total_distance_km} km</strong></div>
        <div class="jsum-stat"><span>TRAVEL DURATION</span><strong>${s.travel_duration_min} min</strong></div>
        <div class="jsum-stat"><span>HIGH / CRITICAL SEGMENTS</span><strong style="color:#ef4444;">${s.high_risk_count}</strong></div>
        <div class="jsum-stat"><span>MODERATE SEGMENTS</span><strong style="color:#eab308;">${s.moderate_risk_count}</strong></div>
      </div>
      <div class="jsum-section">
        <h4>ROUTE &amp; ENVIRONMENT</h4>
        <p><b>Origin:</b> ${esc(s.origin)} &nbsp;→&nbsp; <b>Destination:</b> ${esc(s.destination)}</p>
        <p><b>Hazards Detected:</b> ${esc((s.hazard_types_detected || []).join(", ") || "Standard Corridor")}</p>
        <p><b>Weather Encountered:</b> ${esc((s.weather_conditions_encountered || []).join(" | ") || "N/A")}</p>
      </div>
      <div class="jsum-section">
        <h4>AI-RECOMMENDED SAFETY PRECAUTIONS</h4>
        <ul style="padding-left:18px;">${(s.recommended_precautions || []).map(p => `<li>${esc(p)}</li>`).join("")}</ul>
      </div>
      <div class="jsum-section">
        <h4>KEY SHAP EXPLANATIONS (HYBRID GNN–TRANSFORMER)</h4>
        ${(s.shap_explanations || []).map(x => `<p><b>${esc(x.segment)} (${esc(x.risk)}):</b> ${esc(x.narrative)}</p>`).join("")}
      </div>
      <div class="jsum-section">
        <h4>KEY LIME LOCAL EXPLANATIONS</h4>
        ${(s.lime_explanations || []).map(x => `<p><b>${esc(x.segment)} (R² ${x.fidelity_r2}):</b> ${(x.top_weights || []).map(w => `${esc(w.feature)} (${w.value >= 0 ? "+" : ""}${w.value})`).join(", ")}</p>`).join("")}
      </div>
    `;
    $("journeySummaryModal").classList.add("open");
  } catch (e) {
    showToast("Could not generate journey summary report.", "error");
  }
}

// ============================================================
// AUTOMATIC ACCIDENT DETECTION & EMERGENCY CALL (POLICE / 108)
// ============================================================
const autoCrashState = {
  enabled: true,
  target: "both",
  countdownTimer: null,
  callTimer: null,
  callSeconds: 0,
  secondsLeft: 10,
  activeModalOpen: false,
  lastSpeedKmh: null,
  lastTriggerTs: 0,
  triggerContext: null,
};

function getEmergencyTargetText(target) {
  if (target === "police") return "112 / 100 (Police)";
  if (target === "ambulance") return "108 (Ambulance)";
  return "108 (Ambulance) & 112 (Police)";
}

function playEmergencyTone() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const now = ctx.currentTime;
    [0, 0.28, 0.56].forEach(offset => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(880, now + offset);
      osc.frequency.setValueAtTime(660, now + offset + 0.12);
      gain.gain.setValueAtTime(0.16, now + offset);
      gain.gain.exponentialRampToValueAtTime(0.001, now + offset + 0.24);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + offset);
      osc.stop(now + offset + 0.25);
    });
    setTimeout(() => {
      if (ctx.state !== "closed") ctx.close().catch(() => {});
    }, 1200);
  } catch (e) {}
}

function stopInAppEmergencyCallTimer() {
  if (autoCrashState.callTimer) {
    clearInterval(autoCrashState.callTimer);
    autoCrashState.callTimer = null;
  }
}

function startInAppEmergencyCallTimer() {
  stopInAppEmergencyCallTimer();
  autoCrashState.callSeconds = 0;
  const fmt = s => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
  if ($("crashCallTimer")) $("crashCallTimer").textContent = "00:00";
  autoCrashState.callTimer = setInterval(() => {
    autoCrashState.callSeconds += 1;
    if ($("crashCallTimer")) $("crashCallTimer").textContent = fmt(autoCrashState.callSeconds);
  }, 1000);
}

function initAutoAccidentCallSystem() {
  const toggle = $("autoCrashSosToggle");
  const stateLabel = $("autoCrashSosState");
  const targetSel = $("autoCrashTargetSelect");

  if (toggle) {
    autoCrashState.enabled = toggle.checked;
    toggle.addEventListener("change", () => {
      autoCrashState.enabled = toggle.checked;
      if (stateLabel) stateLabel.textContent = autoCrashState.enabled ? "ENABLED" : "DISABLED";
      showToast(
        autoCrashState.enabled
          ? "Automatic Police / 108 Accident Call ENABLED."
          : "Automatic Police / 108 Accident Call DISABLED.",
        autoCrashState.enabled ? "success" : "warning"
      );
    });
  }

  if (targetSel) {
    autoCrashState.target = targetSel.value;
    targetSel.addEventListener("change", () => {
      autoCrashState.target = targetSel.value;
    });
  }

  if ($("sosSimulateCrashBtn")) {
    $("sosSimulateCrashBtn").addEventListener("click", () => {
      if ($("sosModal")) $("sosModal").classList.remove("open");
      triggerAutomaticAccidentAlert(
        "ACCIDENT_IMPACT_REPORTED",
        "Collision / accident detected. Initiating automatic emergency call to Police & 108.",
        true
      );
    });
  }

  if ($("jSimulateCrashBtn")) {
    $("jSimulateCrashBtn").addEventListener("click", () => {
      triggerAutomaticAccidentAlert(
        "JOURNEY_ACCIDENT_DETECTED",
        "Accident detected along active route. Initiating automatic emergency call to Police & 108.",
        true
      );
    });
  }

  if ($("cancelAutoCallBtn")) {
    $("cancelAutoCallBtn").addEventListener("click", cancelAutomaticAccidentCall);
  }

  if ($("dispatchNowBtn")) {
    $("dispatchNowBtn").addEventListener("click", () => {
      clearInterval(autoCrashState.countdownTimer);
      autoCrashState.countdownTimer = null;
      dispatchEmergencyCall();
    });
  }

  if ($("endEmergencyCallBtn")) {
    $("endEmergencyCallBtn").addEventListener("click", () => {
      stopInAppEmergencyCallTimer();
      if ("speechSynthesis" in window) window.speechSynthesis.cancel();
      if ($("crashLiveCallTitle")) $("crashLiveCallTitle").textContent = "📵 EMERGENCY CALL ENDED";
      if ($("crashLiveCallSub")) $("crashLiveCallSub").textContent = "Dispatch log & GPS coordinates remain saved.";
      showToast("Emergency call ended. Dispatch record saved.", "info");
    });
  }

  if ($("closeAutoAccidentBtn")) {
    $("closeAutoAccidentBtn").addEventListener("click", () => {
      stopInAppEmergencyCallTimer();
      if ("speechSynthesis" in window) window.speechSynthesis.cancel();
      if ($("autoAccidentModal")) $("autoAccidentModal").classList.remove("open");
      autoCrashState.activeModalOpen = false;
    });
  }

  // Listen to device accelerometer for sudden high-G collision impact (mobile/supported devices)
  if ("DeviceMotionEvent" in window) {
    window.addEventListener("devicemotion", ev => {
      if (!autoCrashState.enabled || autoCrashState.activeModalOpen) return;
      const acc = ev.accelerationIncludingGravity || ev.acceleration;
      if (!acc) return;
      const mag = Math.hypot(acc.x || 0, acc.y || 0, acc.z || 0);
      if (mag > 32.0) {
        triggerAutomaticAccidentAlert(
          "HIGH_G_IMPACT_SENSOR",
          `Sudden high-G impact (${mag.toFixed(1)} m/s²) detected by motion sensor.`
        );
      }
    });
  }

  loadEmergencyDispatchHistory();
}

function checkSpeedDropAccident(speedKmh, lat, lon) {
  if (!autoCrashState.enabled || autoCrashState.activeModalOpen) {
    autoCrashState.lastSpeedKmh = speedKmh;
    return;
  }
  const prev = autoCrashState.lastSpeedKmh;
  autoCrashState.lastSpeedKmh = speedKmh;
  if (prev != null && prev >= 48 && speedKmh <= 5) {
    currentGPS.latitude = lat;
    currentGPS.longitude = lon;
    triggerAutomaticAccidentAlert(
      "SUDDEN_DECELERATION_CRASH",
      `Sudden speed drop from ${Math.round(prev)} km/h to ${Math.round(speedKmh)} km/h detected.`
    );
  }
}

function triggerAutomaticAccidentAlert(triggerType, description, forceManual = false) {
  const nowMs = Date.now();
  if (!forceManual && (!autoCrashState.enabled || (nowMs - autoCrashState.lastTriggerTs) < 25000)) {
    return;
  }
  if (autoCrashState.activeModalOpen) return;

  autoCrashState.lastTriggerTs = nowMs;
  autoCrashState.activeModalOpen = true;
  autoCrashState.secondsLeft = 10;

  const lat = Number(currentGPS.latitude || 12.9716);
  const lon = Number(currentGPS.longitude || 77.5946);
  const speedKmh = Math.round((currentGPS.speed || 0) * 3.6);
  const target = autoCrashState.target || "both";

  autoCrashState.triggerContext = {
    trigger_type: triggerType,
    notes: description,
    service_target: target,
    latitude: lat,
    longitude: lon,
    speed_kmh: speedKmh,
    city: selectedCity || currentGPS.city || "Bangalore",
  };

  if ($("crashTriggerBadge")) $("crashTriggerBadge").textContent = triggerType.replaceAll("_", " ");
  if ($("crashModalDesc")) $("crashModalDesc").textContent = description;
  if ($("crashTargetLabel")) $("crashTargetLabel").textContent = getEmergencyTargetText(target);
  if ($("crashCoordsLabel")) $("crashCoordsLabel").textContent = `${lat.toFixed(5)}° N, ${lon.toFixed(5)}° E (${autoCrashState.triggerContext.city})`;
  if ($("crashTriggerLabel")) $("crashTriggerLabel").textContent = triggerType;
  if ($("crashCountdownNum")) $("crashCountdownNum").textContent = "10";
  if ($("crashCountdownBox")) $("crashCountdownBox").style.display = "flex";
  if ($("crashCountdownActions")) $("crashCountdownActions").style.display = "grid";
  if ($("crashDispatchReceipt")) $("crashDispatchReceipt").style.display = "none";
  if ($("autoAccidentModal")) $("autoAccidentModal").classList.add("open");

  playEmergencyTone();
  speakAlert(
    `Accident detected! Automatically calling ${getEmergencyTargetText(target)} in 10 seconds. Press cancel if you are safe.`,
    `ప్రమాదం గుర్తించబడింది! 10 సెకన్లలో పోలీస్ 112 మరియు 108 అంబులెన్స్‌కు కాల్ చేయబడుతుంది. మీరు సురక్షితంగా ఉంటే క్యాన్సిల్ నొక్కండి.`
  );

  clearInterval(autoCrashState.countdownTimer);
  autoCrashState.countdownTimer = setInterval(() => {
    autoCrashState.secondsLeft -= 1;
    if ($("crashCountdownNum")) {
      $("crashCountdownNum").textContent = String(Math.max(0, autoCrashState.secondsLeft));
    }
    if (autoCrashState.secondsLeft <= 3 && autoCrashState.secondsLeft > 0) {
      playEmergencyTone();
    }
    if (autoCrashState.secondsLeft <= 0) {
      clearInterval(autoCrashState.countdownTimer);
      autoCrashState.countdownTimer = null;
      dispatchEmergencyCall();
    }
  }, 1000);
}

function cancelAutomaticAccidentCall() {
  clearInterval(autoCrashState.countdownTimer);
  autoCrashState.countdownTimer = null;
  stopInAppEmergencyCallTimer();
  autoCrashState.activeModalOpen = false;
  if ($("autoAccidentModal")) $("autoAccidentModal").classList.remove("open");
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  showToast("Emergency auto-call cancelled — marked safe.", "success");
}

async function dispatchEmergencyCall() {
  const ctx = autoCrashState.triggerContext || {
    trigger_type: "ACCIDENT_IMPACT_DETECTED",
    service_target: autoCrashState.target || "both",
    latitude: currentGPS.latitude || 12.9716,
    longitude: currentGPS.longitude || 77.5946,
    speed_kmh: 0,
    city: selectedCity || "Bangalore",
    notes: "Automatic emergency accident dispatch",
  };

  if ($("crashCountdownBox")) $("crashCountdownBox").style.display = "none";
  if ($("crashCountdownActions")) $("crashCountdownActions").style.display = "none";

  try {
    const res = await fetch("/api/emergency/accident", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-CSRF-Token": getCSRFToken(),
      },
      body: JSON.stringify(ctx),
    });
    if (handleAuthRedirect(res)) return;
    const data = await res.json();
    const d = data.dispatch || {};
    const targetDisplay = d.dial_numbers || getEmergencyTargetText(ctx.service_target);
    const primaryTel = d.primary_tel || (ctx.service_target === "police" ? "112" : "108");

    if ($("crashLiveCallTitle")) {
      $("crashLiveCallTitle").textContent = d.twilio_placed
        ? `📞 LIVE VOICE CALL CONNECTED — ${targetDisplay}`
        : `📞 EMERGENCY CALL CONNECTED — ${targetDisplay}`;
    }
    if ($("crashLiveCallSub")) {
      $("crashLiveCallSub").textContent = d.call_status_message || "Transmitting live GPS & accident telemetry...";
    }
    startInAppEmergencyCallTimer();

    if ($("crashDispatchReceipt")) {
      $("crashDispatchReceipt").style.display = "grid";
      $("crashReceiptDetails").innerHTML = `
        <b>Dispatch ID #${esc(d.dispatch_id || "LIVE")}:</b> Direct call &amp; SOS packet sent to <b>${esc(targetDisplay)}</b>.<br>
        <b>GPS Transmitted:</b> ${Number(ctx.latitude).toFixed(5)}° N, ${Number(ctx.longitude).toFixed(5)}° E (${esc(d.city || ctx.city)})<br>
        <b>Call Mode:</b> ${esc(d.call_mode || "IN_APP_DIRECT_DISPATCH")} • <b>Time:</b> ${esc(new Date().toLocaleTimeString("en-US"))}
      `;
    }

    if ($("jAlertHistoryList")) {
      const logLine = `[${new Date().toLocaleTimeString("en-US")}] 🚨 AUTO-CALL CONNECTED → ${targetDisplay} at ${Number(ctx.latitude).toFixed(4)}, ${Number(ctx.longitude).toFixed(4)}`;
      journeyState.alertHistory.unshift(logLine);
      $("jAlertHistoryList").innerHTML = journeyState.alertHistory.slice(0, 12).map(x => `<li>${esc(x)}</li>`).join("");
    }

    speakAlert(
      `Emergency call connected to ${targetDisplay}. Transmitting your live location at ${d.city || ctx.city}.`,
      `అత్యవసర కాల్ ${primaryTel}కు కనెక్ట్ చేయబడింది. మీ లైవ్ లొకేషన్ పంపబడింది.`
    );
    showToast(`🚨 Emergency call connected to ${targetDisplay}!`, "error", 6000);
    loadEmergencyDispatchHistory();
  } catch (e) {
    startInAppEmergencyCallTimer();
    if ($("crashDispatchReceipt")) {
      $("crashDispatchReceipt").style.display = "grid";
      $("crashReceiptDetails").textContent = "In-app emergency dispatch active. Check server connection to store dispatch receipt.";
    }
  }
}

async function loadEmergencyDispatchHistory() {
  const listEl = $("sosDispatchHistoryList");
  if (!listEl) return;
  try {
    const res = await fetch("/api/emergency/history");
    if (handleAuthRedirect(res) || !res.ok) return;
    const data = await res.json();
    const items = data.dispatches || [];
    if (!items.length) {
      listEl.innerHTML = `<li>No automatic emergency dispatches recorded yet.</li>`;
      return;
    }
    listEl.innerHTML = items.slice(0, 6).map(item => `
      <li>🚨 #${item.dispatch_id} • <b>${esc(item.dial_numbers)}</b> • ${esc(item.city || "GPS")} (${Number(item.latitude || 0).toFixed(3)}, ${Number(item.longitude || 0).toFixed(3)}) • ${esc(item.status)}</li>
    `).join("");
  } catch (e) {}
}
