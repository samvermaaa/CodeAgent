import React from "react";

/** Props for the primary button. */
export interface ButtonProps {
  label: string;
  onClick?: () => void;
}

/**
 * Primary call-to-action button.
 */
export const Button = ({ label, onClick }: ButtonProps) => {
  return <button onClick={onClick}>{label}</button>;
};

export function formatLabel(label: string): string {
  return label.trim().toUpperCase();
}
