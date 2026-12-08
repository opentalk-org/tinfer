/** Reads a saved value; anything missing or unreadable yields the fallback. */
export function load<T>(key: string, fallback: T): T {
  const raw = localStorage.getItem(`tinfer-viewer/${key}`);
  if (raw === null) return fallback;
  try {
    const value = JSON.parse(raw) as T;
    // Saved objects gain fields over time; missing ones take the current defaults.
    return typeof fallback === "object" && fallback !== null && !Array.isArray(fallback) ? { ...fallback, ...value } : value;
  } catch {
    return fallback;
  }
}

export function save(key: string, value: unknown): void {
  localStorage.setItem(`tinfer-viewer/${key}`, JSON.stringify(value));
}
