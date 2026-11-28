/** Minimal accessible tab switcher (buttons with aria-selected, panes with `hidden`). */

export interface TabSpec { id: string; tab: HTMLElement; pane: HTMLElement }
export interface Tabs {
  select(id: string): void;
  setEnabled(id: string, enabled: boolean): void;
  readonly current: string;
}

export function setupTabs(specs: TabSpec[], onChange?: (id: string) => void): Tabs {
  let current = specs[0].id;
  const apply = () => {
    for (const s of specs) {
      const on = s.id === current;
      s.tab.setAttribute('aria-selected', String(on));
      s.pane.hidden = !on;
    }
  };
  const select = (id: string) => {
    const s = specs.find((x) => x.id === id);
    if (!s || (s.tab as HTMLButtonElement).disabled) return;
    current = id;
    apply();
    onChange?.(id);
  };
  for (const s of specs) s.tab.addEventListener('click', () => select(s.id));
  apply();
  return {
    select,
    setEnabled(id, enabled) {
      const s = specs.find((x) => x.id === id);
      if (!s) return;
      (s.tab as HTMLButtonElement).disabled = !enabled;
      if (!enabled && current === id) select(specs[0].id);
    },
    get current() { return current; },
  };
}
