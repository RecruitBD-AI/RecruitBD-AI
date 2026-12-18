import { MonitorIcon, MoonIcon, SunIcon } from "lucide-react";
import { memo } from "react";

import { useTheme } from "@/components/theme-provider";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";

const OPTIONS = [
  { value: "light", label: "Light theme", icon: SunIcon },
  { value: "dark", label: "Dark theme", icon: MoonIcon },
  { value: "system", label: "System theme", icon: MonitorIcon },
] as const;

export const ThemeToggle = memo(function ThemeToggle() {
  const { theme, setTheme } = useTheme();

  return (
    <ToggleGroup
      aria-label="Color theme"
      spacing={0}
      variant="outline"
      size="sm"
      value={[theme]}
      onValueChange={(next) => {
        const value = next[0];
        if (value === "light" || value === "dark" || value === "system") {
          setTheme(value);
        }
      }}
    >
      {OPTIONS.map(({ value, label, icon: Icon }) => (
        <ToggleGroupItem
          key={value}
          value={value}
          aria-label={label}
          title={label}
          className="data-pressed:bg-muted data-pressed:text-foreground"
        >
          <Icon />
          <span className="sr-only">{label}</span>
        </ToggleGroupItem>
      ))}
    </ToggleGroup>
  );
});
