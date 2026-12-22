// Live refresh for the job page, pool page and submit form. Each part only runs if its element is on the page.
// Server text goes in through textContent, never innerHTML, so it cannot inject markup.
(function () {
  var jobEl = document.getElementById("job");
  var poolBody = document.getElementById("pool-body");
  // session cookie goes along; GETs need no CSRF token
  var opts = { headers: { "Accept": "application/json" }, credentials: "same-origin" };

  function setField(name, value) {
    var el = document.querySelector('[data-field="' + name + '"]');
    if (el) el.textContent = (value === null || value === undefined || value === "") ? "-" : value;
  }

  function refreshJob() {
    fetch("/jobs/" + jobEl.dataset.jobId, opts).then(function (r) { return r.json(); }).then(function (j) {
      var s = document.querySelector('[data-field="state"]');
      if (s) { s.textContent = j.state; s.className = "badge " + j.state; }
      setField("gpu_name", j.gpu_name);
      setField("queue_position", j.queue_position);
      setField("result_note", j.result_note);
      // remaining_s is null when unknown
      var msg = "";
      if (j.state === "held") msg = "Waiting: " + (j.held_reason || "");
      else if (j.state === "queued") msg = "Waiting for the scheduler to place this job.";
      else if (j.state === "running") msg = "Running on " + (j.gpu_name || "a GPU") + (j.remaining_s !== null ? " - about " + j.remaining_s + " s left." : ".");
      else if (j.state === "completed") msg = "Finished.";
      setField("message", msg);
    // ignore a failed poll, the next tick retries
    }).catch(function () {});
  }

  // with cls the text is shown as a coloured badge
  function cell(tr, text, cls) {
    var td = document.createElement("td");
    if (cls) { var b = document.createElement("span"); b.className = "badge " + cls; b.textContent = text; td.appendChild(b); }
    else td.textContent = text;
    tr.appendChild(td);
  }

  function refreshPool() {
    fetch("/pool", opts).then(function (r) { return r.json(); }).then(function (p) {
      document.getElementById("queue").textContent = p.queue_length;
      poolBody.textContent = "";
      p.gpus.forEach(function (g) {
        var tr = document.createElement("tr");
        cell(tr, g.name + (g.simulated ? " (simulated)" : ""));
        var pv = document.createElement("td");
        pv.textContent = (g.provider || "-") + " ";
        var ob = document.createElement("span"); ob.className = "badge " + (g.online ? "free" : "removed"); ob.textContent = g.online ? "online" : "offline";
        pv.appendChild(ob); tr.appendChild(pv);
        cell(tr, g.memory_gb + " GB");
        var st = g.busy ? "busy" : (g.status === "removed" ? "removed" : "free");
        cell(tr, st, g.busy ? "running" : (g.status === "removed" ? "removed" : "free"));
        var who = g.busy ? (g.who + (g.job_id ? " - job #" + g.job_id : "") + (g.free_in_s !== null ? " - free in ~" + g.free_in_s + " s" : "")) : "-";
        cell(tr, who);
        cell(tr, g.util_pct !== null ? Math.round(g.util_pct) + "% - " + Math.round(g.mem_used_mb) + " MB" : "-");
        poolBody.appendChild(tr);
      });
    }).catch(function () {});
  }

  // logOffset lets the server send only the new part of the log
  var logEl = document.getElementById("log"), logOffset = 0, logDone = false;
  function refreshLog() {
    if (!logEl || logDone) return;
    fetch("/jobs/" + jobEl.dataset.jobId + "/log?offset=" + logOffset, opts).then(function (r) { return r.json(); }).then(function (d) {
      if (d.text) {
        // don't yank the view down if the user scrolled up to read
        var atEnd = logEl.scrollTop + logEl.clientHeight >= logEl.scrollHeight - 20;
        logEl.textContent += d.text;
        if (logEl.textContent.length > 200000) logEl.textContent = logEl.textContent.slice(-150000);
        if (atEnd) logEl.scrollTop = logEl.scrollHeight;
      }
      logOffset = d.offset;
      // finished and nothing new: stop polling
      if (d.state === "completed" && !d.text) logDone = true;
    }).catch(function () {});
  }

  // submit form: only show the inputs for the chosen job kind
  var kind = document.getElementById("kind");
  if (kind) {
    var sync = function () {
      document.getElementById("by-template").style.display = kind.value === "template" ? "" : "none";
      document.getElementById("by-script").style.display = kind.value === "script" ? "" : "none";
      document.getElementById("by-session").style.display = kind.value === "session" ? "" : "none";
    };
    kind.addEventListener("change", sync); sync();
  }

  // interactive terminal, only while the job is running
  var termBox = document.getElementById("term-box");
  // termAfter = last output id received
  var termAfter = 0;
  // no form token needed for JSON posts (see auth.check_csrf)
  function csrfJson() { return { "Content-Type": "application/json", "Accept": "application/json" }; }
  // 409/400 = not running or not a session, so hide the terminal
  function pollTerm() {
    fetch("/jobs/" + jobEl.dataset.jobId + "/term?after=" + termAfter, opts).then(function (r) {
      if (r.status === 409 || r.status === 400) { termBox.hidden = true; return null; }
      return r.json();
    }).then(function (d) {
      if (!d) return;
      termBox.hidden = false;
      if (d.text) {
        var t = document.getElementById("term");
        t.textContent += d.text;
        if (t.textContent.length > 200000) t.textContent = t.textContent.slice(-150000);
        t.scrollTop = t.scrollHeight;
      }
      termAfter = d.after;
    }).catch(function () {});
  }
  if (termBox) {
    setInterval(pollTerm, 700); pollTerm();
    document.getElementById("term-form").addEventListener("submit", function (ev) {
      ev.preventDefault();
      var inp = document.getElementById("term-input"); var line = inp.value; inp.value = "";
      var t = document.getElementById("term"); t.textContent += "$ " + line + "\n";
      fetch("/jobs/" + jobEl.dataset.jobId + "/term", { method: "POST", headers: csrfJson(), credentials: "same-origin",
        body: JSON.stringify({ data: line + "\n" }) }).catch(function () {});
    });
  }

  if (jobEl) { refreshJob(); refreshLog(); setInterval(refreshJob, 3000); setInterval(refreshLog, 1500); }
  if (poolBody) { setInterval(refreshPool, 3000); }
})();
