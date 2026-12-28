(() => {
  try {
    const stored = localStorage.getItem("harmony.theme");
    const pref = stored === "light" || stored === "dark" || stored === "system" ? stored : "dark";
    const resolved =
      pref === "system"
        ? window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches
          ? "light"
          : "dark"
        : pref;
    document.documentElement.setAttribute("data-theme", resolved);
    document.documentElement.setAttribute("data-theme-pref", pref);
  } catch {
    document.documentElement.setAttribute("data-theme", "dark");
    document.documentElement.setAttribute("data-theme-pref", "dark");
  }
})();
