(() => {
  const layout = document.querySelector(".app-layout");
  const sidebar = document.querySelector(".app-sidebar");
  const toggle = document.querySelector(".sidebar-toggle");
  if (!layout || !sidebar || !toggle) return;

  const storageKey = "mafe-sidebar-collapsed";
  const setCollapsed = (collapsed) => {
    layout.classList.toggle("sidebar-collapsed", collapsed);
    sidebar.setAttribute("aria-hidden", String(collapsed));
    sidebar.inert = collapsed;
    toggle.setAttribute("aria-expanded", String(!collapsed));
    toggle.setAttribute("aria-label", collapsed ? "Show navigation" : "Hide navigation");
    toggle.querySelector("span").textContent = collapsed ? "☰" : "‹";
  };

  setCollapsed(localStorage.getItem(storageKey) === "true");
  toggle.addEventListener("click", () => {
    const collapsed = !layout.classList.contains("sidebar-collapsed");
    localStorage.setItem(storageKey, String(collapsed));
    setCollapsed(collapsed);
  });
})();
