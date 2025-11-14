const form = document.getElementById("upload-form");
const statusBox = document.getElementById("status");
const statusText = document.getElementById("status-text");
const submitBtn = document.getElementById("submit-btn");
const resultsCard = document.getElementById("results-card");
const timelineEl = document.getElementById("timeline");
const segmentsEl = document.getElementById("segments");
const targetAudioPlayer = document.getElementById("target-audio-player");

function showStatus(msg) {
  statusBox.classList.remove("hidden");
  statusText.textContent = msg;
}

function hideStatus() {
  statusBox.classList.add("hidden");
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const mixtureInput = document.getElementById("mixture");
  const targetInput = document.getElementById("target");

  if (!mixtureInput.files[0] || !targetInput.files[0]) {
    alert("Please select both mixture and target audio files.");
    return;
  }

  const formData = new FormData();
  formData.append("mixture_file", mixtureInput.files[0]);
  formData.append("target_file", targetInput.files[0]);

  submitBtn.disabled = true;
  showStatus("Processing audio… this may take a little while.");

  try {
    const res = await fetch("/api/process", {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      throw new Error("Server error");
    }

    const data = await res.json();
    hideStatus();
    renderResults(data);
  } catch (err) {
    console.error(err);
    showStatus("Something went wrong. Check the console for details.");
  } finally {
    submitBtn.disabled = false;
  }
});

function renderResults(data) {
  const segments = data.segments || [];
  const audioUrl = data.target_audio_url;

  // Show audio player
  if (audioUrl) {
    targetAudioPlayer.src = audioUrl;
  }

  // Reveal results card
  resultsCard.classList.remove("hidden");

  // Clear old timeline & segments
  timelineEl.innerHTML = "";
  segmentsEl.innerHTML = "";

  if (!segments.length) {
    segmentsEl.innerHTML = "<p>No speech segments detected.</p>";
    return;
  }

  const totalDuration = segments[segments.length - 1].end;

  // Build timeline segments
  segments.forEach((seg) => {
    const startPct = (seg.start / totalDuration) * 100;
    const widthPct = ((seg.end - seg.start) / totalDuration) * 100;

    const div = document.createElement("div");
    div.className =
      "timeline-segment " +
      (seg.speaker === "Target" ? "target" : "other");

    div.style.left = `${startPct}%`;
    div.style.width = `${widthPct}%`;
    div.title = `${seg.speaker} [${seg.start.toFixed(
      2
    )}s - ${seg.end.toFixed(2)}s]`;

    div.textContent = seg.speaker === "Target" ? "🎯" : "👥";

    timelineEl.appendChild(div);

    // Segment list item
    const item = document.createElement("div");
    item.className =
      "segment-item " +
      (seg.speaker === "Target" ? "target" : "other");

    const header = document.createElement("div");
    header.className = "segment-header";

    const timeSpan = document.createElement("span");
    timeSpan.textContent = `${seg.start.toFixed(
      2
    )}s → ${seg.end.toFixed(2)}s`;

    const tag = document.createElement("span");
    tag.className =
      "badge " + (seg.speaker === "Target" ? "target" : "other");
    tag.textContent = seg.speaker;

    header.appendChild(timeSpan);
    header.appendChild(tag);

    const text = document.createElement("div");
    text.className = "segment-text";
    text.textContent = seg.text || "(no speech)";

    item.appendChild(header);
    item.appendChild(text);

    segmentsEl.appendChild(item);
  });
}
