// Decorative network animation behind the login and home pages.
// Still frame for reduced motion, paused while the tab is hidden.
(function () {
  var cv = document.getElementById("netbg"); if (!cv) return;
  // teal on the exchange, red on the college portal
  var rgb = document.body.classList.contains("exchange") ? "15,118,110" : "214,72,72";
  // cap the pixel ratio at 2: sharp enough without being slow
  var ctx = cv.getContext("2d"), w = 0, h = 0, dpr = Math.min(window.devicePixelRatio || 1, 2), nodes = [], raf = null;
  var still = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  // number of nodes follows the screen area
  function size() {
    w = window.innerWidth; h = window.innerHeight;
    cv.width = w * dpr; cv.height = h * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    var n = Math.max(24, Math.min(70, Math.round(w * h / 17000)));
    nodes = [];
    for (var i = 0; i < n; i++) nodes.push({ x: Math.random() * w, y: Math.random() * h, vx: (Math.random() - .5) * .35, vy: (Math.random() - .5) * .35, r: 1.6 + Math.random() * 2 });
  }
  // nodes closer than 150px get a line that fades with distance
  function frame() {
    ctx.clearRect(0, 0, w, h);
    for (var i = 0; i < nodes.length; i++) {
      var a = nodes[i];
      if (!still) { a.x += a.vx; a.y += a.vy; if (a.x < 0 || a.x > w) a.vx *= -1; if (a.y < 0 || a.y > h) a.vy *= -1; }
      for (var j = i + 1; j < nodes.length; j++) {
        var b = nodes[j], dx = a.x - b.x, dy = a.y - b.y, d = Math.sqrt(dx * dx + dy * dy);
        if (d < 150) { ctx.strokeStyle = "rgba(" + rgb + "," + (0.16 * (1 - d / 150)).toFixed(3) + ")"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke(); }
      }
      ctx.fillStyle = "rgba(" + rgb + ",.38)"; ctx.beginPath(); ctx.arc(a.x, a.y, a.r, 0, 6.2832); ctx.fill();
    }
    if (!still) raf = requestAnimationFrame(frame);
  }
  size(); frame();
  window.addEventListener("resize", function () { size(); if (still) frame(); });
  document.addEventListener("visibilitychange", function () {
    if (still) return;
    if (document.hidden) { cancelAnimationFrame(raf); } else { raf = requestAnimationFrame(frame); }
  });
})();
