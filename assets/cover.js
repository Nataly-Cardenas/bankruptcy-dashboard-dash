/* Paralaje sutil de la portada con el puntero (desactivado si el usuario prefiere menos movimiento). */
(function () {
  var rm = window.matchMedia('(prefers-reduced-motion: reduce)');
  document.addEventListener('pointermove', function (e) {
    if (rm.matches) return;
    var l = document.querySelector('.landing');
    if (!l || l.offsetParent === null) return;
    l.style.setProperty('--px', (e.clientX / window.innerWidth - 0.5).toFixed(3));
    l.style.setProperty('--py', (e.clientY / window.innerHeight - 0.5).toFixed(3));
  }, { passive: true });
})();
