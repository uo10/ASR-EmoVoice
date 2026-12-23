export const ease = [0.22, 1, 0.36, 1] as const
export const smooth = { duration: 0.28, ease } as const
export const quick = { duration: 0.18, ease } as const
export const spring = { type: 'spring', stiffness: 420, damping: 38, mass: 0.8 } as const
export const soft = { duration: 0.32, ease } as const
export const fade = { duration: 0.18, ease } as const
export const appear = {
  initial: { opacity: 0, y: 6 },
  animate: { opacity: 1, y: 0 },
  exit: { opacity: 0, y: -4 },
  transition: quick,
} as const
export const layer = {
  initial: { opacity: 0, scale: 0.97 },
  animate: { opacity: 1, scale: 1 },
  exit: { opacity: 0, scale: 0.97 },
  transition: { duration: 0.16, ease },
} as const
