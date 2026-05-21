const form = document.getElementById("claim-form");
const input = document.getElementById("claim");
const contextInput = document.getElementById("context");
const output = document.getElementById("output");
const log = document.getElementById("log");
const evidence = document.getElementById("evidence");
const sources = document.getElementById("sources");
const runBtn = document.getElementById("run-btn");
const statusText = document.getElementById("status-text");

let source = null;
let sourceSet = new Set();

function appendLog(message, level = "info") {
    const entry = document.createElement("div");
    entry.className = "log-entry";
    const time = new Date().toLocaleTimeString();
    entry.innerHTML = `<strong>[${time}]</strong> ${message}`;
    if (level === "error") {
        entry.style.color = "#c0392b";
    }
    log.appendChild(entry);
    log.scrollTop = log.scrollHeight;
}

function setStatus(message, running) {
    statusText.textContent = message;
    document.body.dataset.running = running ? "true" : "false";
}

function resetUI() {
    output.textContent = "";
    log.textContent = "";
    evidence.textContent = "";
    sources.textContent = "";
    sourceSet = new Set();
}

form.addEventListener("submit", (event) => {
    event.preventDefault();
    const claim = input.value.trim();
    const context = contextInput.value.trim();
    if (!claim) {
        appendLog("Please enter a claim.", "error");
        return;
    }

    if (source) {
        source.close();
        source = null;
    }

    resetUI();
    setStatus("Starting...", true);
    runBtn.disabled = true;

    const url = `/stream?claim=${encodeURIComponent(claim)}&context=${encodeURIComponent(context)}`;
    source = new EventSource(url);

    source.addEventListener("status", (evt) => {
        try {
            const data = JSON.parse(evt.data);
            appendLog(data.message || "Status update");
            setStatus(data.message || "Running...", true);
        } catch (err) {
            appendLog("Status update received.");
        }
    });

    source.addEventListener("evidence", (evt) => {
        try {
            const data = JSON.parse(evt.data);
            evidence.textContent = data.text || "";
        } catch (err) {
            evidence.textContent = "";
        }
    });

    source.addEventListener("source", (evt) => {
        try {
            const data = JSON.parse(evt.data);
            const url = data.url;
            const title = data.title || url;
            if (!url || sourceSet.has(url)) {
                return;
            }
            sourceSet.add(url);
            const item = document.createElement("li");
            item.className = "source-item";
            const link = document.createElement("a");
            link.href = url;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
            link.textContent = title;
            item.appendChild(link);
            sources.appendChild(item);
        } catch (err) {
            appendLog("Failed to parse source link.");
        }
    });

    source.addEventListener("token", (evt) => {
        try {
            const data = JSON.parse(evt.data);
            output.textContent += data.text || "";
            output.scrollTop = output.scrollHeight;
        } catch (err) {
            output.textContent += evt.data || "";
        }
    });

    source.addEventListener("error", (evt) => {
        let message = "Stream error.";
        if (evt && evt.data) {
            try {
                const data = JSON.parse(evt.data);
                message = data.message || message;
            } catch (err) {
                message = evt.data;
            }
        }
        appendLog(message, "error");
        setStatus("Error", false);
        runBtn.disabled = false;
        if (source) {
            source.close();
            source = null;
        }
    });

    source.addEventListener("done", (evt) => {
        let ok = true;
        if (evt && evt.data) {
            try {
                const data = JSON.parse(evt.data);
                ok = Boolean(data.ok);
            } catch (err) {
                ok = true;
            }
        }

        setStatus(ok ? "Done" : "Done with errors", false);
        runBtn.disabled = false;
        if (source) {
            source.close();
            source = null;
        }
    });
});
