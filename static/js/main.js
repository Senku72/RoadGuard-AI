/**
 * RoadGuard AI — Global Frontend UI & Theme Manager
 */
(function () {
  "use strict";

  const STORAGE_KEY = "roadguard-theme";

  function applyTheme(theme) {
    const normalized = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-rg-theme", normalized);
    document.documentElement.setAttribute("data-bs-theme", normalized);
    try {
      localStorage.setItem(STORAGE_KEY, normalized);
    } catch (_err) {
      /* Ignore storage quota/privacy restrictions */
    }
    updateToggleButtons(normalized);
    window.dispatchEvent(
      new CustomEvent("rg-theme-changed", { detail: { theme: normalized } })
    );
  }

  function updateToggleButtons(theme) {
    const buttons = document.querySelectorAll("[data-theme-toggle]");
    buttons.forEach((btn) => {
      if (theme === "light") {
        btn.innerHTML = '<i class="bi bi-moon-stars-fill text-primary"></i><span>Dark Mode</span>';
        btn.setAttribute("title", "Switch to Dark Mode");
      } else {
        btn.innerHTML = '<i class="bi bi-sun-fill text-warning"></i><span>Light Mode</span>';
        btn.setAttribute("title", "Switch to Light Mode");
      }
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    const currentTheme =
      document.documentElement.getAttribute("data-rg-theme") || "dark";
    updateToggleButtons(currentTheme);

    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.addEventListener("click", function () {
        const active =
          document.documentElement.getAttribute("data-rg-theme") || "dark";
        applyTheme(active === "dark" ? "light" : "dark");
      });
    });

    const toggleBtn = document.getElementById("sidebarToggleBtn");
    const backdrop = document.getElementById("sidebarBackdrop");

    if (toggleBtn) {
      toggleBtn.addEventListener("click", function () {
        if (window.innerWidth < 992) {
          document.body.classList.toggle("sidebar-mobile-open");
        } else {
          document.body.classList.toggle("sidebar-collapsed");
        }
      });
    }

    if (backdrop) {
      backdrop.addEventListener("click", function () {
        document.body.classList.remove("sidebar-mobile-open");
      });
    }
  });
})();
