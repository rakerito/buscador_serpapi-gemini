import type { SuggestedOption } from "../types/chat";

interface SuggestedOptionsProps {
  options: SuggestedOption[];
  disabled?: boolean;
  onSelect: (option: SuggestedOption) => void;
}

export function SuggestedOptions({
  options,
  disabled = false,
  onSelect,
}: SuggestedOptionsProps) {
  if (options.length === 0) {
    return null;
  }

  return (
    <div className="suggested-options-zone" role="group" aria-label="Opciones sugeridas">
      {options.map((option) => (
        <button
          key={option.id}
          type="button"
          className={`option-pill${option.description ? " option-pill-detailed" : ""}`}
          disabled={disabled}
          onClick={() => onSelect(option)}
        >
          <span className="option-pill-label">{option.label}</span>
          {option.description ? (
            <span className="option-pill-description">{option.description}</span>
          ) : null}
        </button>
      ))}
    </div>
  );
}
