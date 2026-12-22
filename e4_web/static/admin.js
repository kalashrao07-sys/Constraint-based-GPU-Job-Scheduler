// Pop-ups on the Fleet and Requests pages. They only display data; the server checks the admin role.
(function () {
  function closeAll(d) { d.querySelectorAll("[data-close]").forEach(function (b) { b.addEventListener("click", function () { d.close(); }); }); }
  // Fleet: fill the dialog from the chip's data-* attributes, no extra request
  var gd = document.getElementById("gpu-dialog");
  if (gd) {
    closeAll(gd);
    document.querySelectorAll("button.chip[data-gpu]").forEach(function (c) {
      c.addEventListener("click", function () {
        var d = c.dataset, set = function (id, t) { document.getElementById(id).textContent = t; };
        set("gd-title", d.gpu); set("gd-sub", "GPU on " + (c.closest(".fleetcard").querySelector("b").textContent));
        set("gd-state", d.state === "busy" ? "Allocated" : d.state === "free" ? "Available" : "Offline");
        set("gd-mem", d.mem + " GB");
        set("gd-job", d.job ? "Job #" + d.job + " (" + d.user + ")" + (d.left !== "" ? ", about " + Math.max(0, d.left) + " s left" : "") : "-");
        set("gd-util", d.util !== "" ? d.util + "% busy, " + d.used + " MB used" : "-");
        gd.showModal();
      });
    });
  }
  // Requests: point the approve form at the clicked provider
  var ap = document.getElementById("approve-dialog");
  if (ap) {
    closeAll(ap);
    document.querySelectorAll("[data-review]").forEach(function (b) {
      b.addEventListener("click", function () {
        var d = b.dataset;
        document.getElementById("approve-form").action = "/providers/" + encodeURIComponent(d.review) + "/approve";
        document.getElementById("ap-name").textContent = d.name;
        document.getElementById("ap-owner").textContent = d.owner;
        document.getElementById("ap-gpus").textContent = d.gpus;
        document.getElementById("ap-sandbox").textContent = d.sandbox;
        ap.showModal();
      });
    });
  }
})();
