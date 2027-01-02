export type ThemePreference = "dark" | "light" | "system";
export type ResolvedTheme = "dark" | "light";

const THEME_STORAGE_KEY = "harmony.theme";

export function getStoredThemePreference(): ThemePreference {
  try {
    const raw = localStorage.getItem(THEME_STORAGE_KEY);
    if (raw === "dark" || raw === "light" || raw === "system") {
      return raw;
    }
  } catch {
    // Ignore storage access errors
  }
  return "dark";
}

export function resolveTheme(pref: ThemePreference): ResolvedTheme {
  if (pref === "light" || pref === "dark") return pref;
  if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
    return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  }
  return "dark";
}

export function applyThemePreference(pref: ThemePreference): ResolvedTheme {
  const resolved = resolveTheme(pref);
  if (typeof document !== "undefined") {
    document.documentElement.setAttribute("data-theme", resolved);
    document.documentElement.setAttribute("data-theme-pref", pref);
  }
  try {
    localStorage.setItem(THEME_STORAGE_KEY, pref);
  } catch {
    // Ignore storage access errors
  }
  return resolved;
}

export function getActiveResolvedTheme(): ResolvedTheme {
  if (typeof document !== "undefined") {
    const attr = document.documentElement.getAttribute("data-theme");
    if (attr === "light" || attr === "dark") return attr;
  }
  return resolveTheme(getStoredThemePreference());
}

export function initThemeSwitcher(
  container: ParentNode = document,
  onThemeChange?: (resolved: ResolvedTheme, pref: ThemePreference) => void,
): void {
  const syncButtons = (pref: ThemePreference): void => {
    const btns = Array.from(container.querySelectorAll<HTMLButtonElement>("[data-theme-option]"));
    for (const btn of btns) {
      const opt = btn.dataset.themeOption;
      const active = opt === pref;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    }
  };

  const initialPref = getStoredThemePreference();
  const initialResolved = applyThemePreference(initialPref);
  syncButtons(initialPref);
  onThemeChange?.(initialResolved, initialPref);

  const btns = Array.from(container.querySelectorAll<HTMLButtonElement>("[data-theme-option]"));
  for (const btn of btns) {
    btn.addEventListener("click", () => {
      const next = btn.dataset.themeOption;
      if (next !== "dark" && next !== "light" && next !== "system") return;
      const resolved = applyThemePreference(next);
      syncButtons(next);
      onThemeChange?.(resolved, next);
    });
  }

  if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
    const mql = window.matchMedia("(prefers-color-scheme: light)");
    const handleMediaChange = (): void => {
      const currentPref = getStoredThemePreference();
      if (currentPref === "system") {
        const resolved = applyThemePreference("system");
        syncButtons("system");
        onThemeChange?.(resolved, "system");
      }
    };
    if (typeof mql.addEventListener === "function") {
      mql.addEventListener("change", handleMediaChange);
    }
  }
}
