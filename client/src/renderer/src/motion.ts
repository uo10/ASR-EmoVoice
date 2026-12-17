export const spring = { type: 'spring', stiffness: 335, damping: 32, mass: 0.9 } as const
export const soft = { type: 'spring', stiffness: 155, damping: 25 } as const
export const fade = { duration: 0.21, ease: [0.2, 0.72, 0.25, 1] } as const
export const appear = {
  initial: { opacity: 0, y: 8 },
  animate: { opacity: 1, y: 0 },
  exit: { opacity: 0, y: -8 },
  transition: fade,
} as const
