export function Brand({ size = 31 }: { size?: number }) {
  return (
    <svg aria-hidden width={size} height={size} viewBox="0 0 32 32">
      <defs>
        <linearGradient id="mark" x1="0" x2="1" y1="0" y2=".5">
          <stop stopColor="#36bddd" />
          <stop offset=".58" stopColor="#557cf2" />
          <stop offset="1" stopColor="#8566ed" />
        </linearGradient>
      </defs>
      <path
        d="M3 14v5 M9.5 8v16 M16 4v24 M22.5 10v12 M29 13v5"
        stroke="url(#mark)"
        strokeWidth="4.1"
        strokeLinecap="round"
      />
    </svg>
  )
}
