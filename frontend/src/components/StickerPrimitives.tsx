import React from 'react'
import { motion, useReducedMotion } from 'motion/react'

interface StickerButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'sesame'
  size?: 'md' | 'sm'
}

export const StickerButton: React.FC<StickerButtonProps> = ({
  variant = 'primary',
  size = 'md',
  disabled,
  className = '',
  children,
  type = 'button',
  ...rest
}) => {
  const palette =
    variant === 'secondary'
      ? 'bg-ink text-cream'
      : variant === 'sesame'
      ? 'bg-sesame text-ink'
      : 'bg-cream text-ink'

  const sizing =
    size === 'sm'
      ? 'px-4 py-2.5 text-[14px] leading-none'
      : 'px-[28px] py-[16px] text-[18px] leading-none'

  const interactive = disabled
    ? 'bg-cream text-muted shadow-none translate-x-[2px] translate-y-[2px] cursor-not-allowed'
    : `${palette} cursor-pointer shadow-[4px_4px_0_#2B1608] hover:translate-x-[2px] hover:translate-y-[2px] hover:shadow-[2px_2px_0_#2B1608] active:translate-x-[4px] active:translate-y-[4px] active:shadow-none`

  return (
    <button
      type={type}
      disabled={disabled}
      className={`inline-flex items-center justify-center gap-2 font-sans font-extrabold rounded-[14px] border-[3px] border-ink select-none transition-[transform,box-shadow] duration-100 motion-reduce:transition-none ${sizing} ${interactive} ${className}`}
      {...rest}
    >
      {children}
    </button>
  )
}

interface StickerLabelProps {
  children: React.ReactNode
  tone?: 'sesame' | 'ink' | 'cream'
  tabularNums?: boolean
  shadow?: boolean
  rotate?: number
  slapDelay?: number
  hoverStraighten?: boolean
  className?: string
}

export const StickerLabel: React.FC<StickerLabelProps> = ({
  children,
  tone = 'sesame',
  tabularNums = false,
  shadow = true,
  rotate = 0,
  slapDelay,
  hoverStraighten = false,
  className = '',
}) => {
  const shouldReduce = useReducedMotion()

  const colors =
    tone === 'ink'
      ? 'bg-ink text-cream'
      : tone === 'cream'
      ? 'bg-cream text-ink'
      : 'bg-sesame text-ink'

  const baseClass = `inline-flex items-center gap-1.5 px-3 py-1.5 rounded-[14px] border-[3px] border-ink font-sans font-extrabold text-[14px] leading-none uppercase tracking-[0.06em] select-none ${colors} ${
    tabularNums ? 'tabular-nums' : ''
  } ${shadow ? 'shadow-[4px_4px_0_#2B1608]' : ''} ${className}`

  if (slapDelay !== undefined || hoverStraighten || rotate !== 0) {
    return (
      <motion.span
        className={baseClass}
        style={shouldReduce && rotate ? { transform: `rotate(${rotate}deg)` } : undefined}
        initial={
          shouldReduce
            ? false
            : slapDelay !== undefined
            ? { opacity: 0, scale: 1.2, rotate }
            : { rotate }
        }
        animate={
          shouldReduce
            ? undefined
            : { opacity: 1, scale: 1, rotate }
        }
        transition={
          shouldReduce || slapDelay === undefined
            ? undefined
            : {
                type: 'spring',
                stiffness: 420,
                damping: 18,
                mass: 0.9,
                delay: slapDelay,
              }
        }
        whileHover={
          !shouldReduce && hoverStraighten
            ? { rotate: 0, y: -4, transition: { duration: 0.25, ease: 'easeOut' } }
            : undefined
        }
      >
        {children}
      </motion.span>
    )
  }

  return <span className={baseClass}>{children}</span>
}

interface StickerCardProps {
  children: React.ReactNode
  rotate?: number
  slapDelay?: number
  hoverStraighten?: boolean
  onClick?: () => void
  className?: string
}

export const StickerCard: React.FC<StickerCardProps> = ({
  children,
  rotate = 0,
  slapDelay,
  hoverStraighten = false,
  onClick,
  className = '',
}) => {
  const shouldReduce = useReducedMotion()

  const baseClass = `bg-cream text-ink rounded-[20px] border-[3px] border-ink shadow-[4px_4px_0_#2B1608] ${className}`

  const interactiveProps = onClick
    ? {
        role: 'button' as const,
        tabIndex: 0,
        onKeyDown: (e: React.KeyboardEvent<HTMLDivElement>) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault()
            onClick()
          }
        },
      }
    : {}

  if (slapDelay !== undefined || hoverStraighten || rotate !== 0) {
    return (
      <motion.div
        onClick={onClick}
        {...interactiveProps}
        className={baseClass}
        style={shouldReduce && rotate ? { transform: `rotate(${rotate}deg)` } : undefined}
        initial={
          shouldReduce
            ? false
            : slapDelay !== undefined
            ? { opacity: 0, scale: 1.2, rotate }
            : { rotate }
        }
        animate={
          shouldReduce
            ? undefined
            : { opacity: 1, scale: 1, rotate }
        }
        transition={
          shouldReduce || slapDelay === undefined
            ? undefined
            : {
                type: 'spring',
                stiffness: 420,
                damping: 18,
                mass: 0.9,
                delay: slapDelay,
              }
        }
        whileHover={
          !shouldReduce && hoverStraighten
            ? { rotate: 0, y: -4, transition: { duration: 0.25, ease: 'easeOut' } }
            : undefined
        }
      >
        {children}
      </motion.div>
    )
  }

  return (
    <div onClick={onClick} {...interactiveProps} className={baseClass}>
      {children}
    </div>
  )
}

interface SectionProps {
  id?: string
  band?: 'paper' | 'cream' | 'ink'
  animateOnView?: boolean
  className?: string
  innerClassName?: string
  children: React.ReactNode
}

export const Section: React.FC<SectionProps> = ({
  id,
  band = 'paper',
  animateOnView = true,
  className = '',
  innerClassName = '',
  children,
}) => {
  const shouldReduce = useReducedMotion()

  const bandClass =
    band === 'cream'
      ? 'bg-cream text-ink border-y-[3px] border-ink'
      : band === 'ink'
      ? 'bg-ink text-cream surface-ink'
      : 'bg-paper text-ink'

  return (
    <section id={id} className={`w-full py-16 md:py-[104px] ${bandClass} ${className}`}>
      {animateOnView && !shouldReduce ? (
        <motion.div
          className={`max-w-[1200px] mx-auto px-4 md:px-6 ${innerClassName}`}
          initial={{ opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 'some' }}
          transition={{ duration: 0.35, ease: [0.16, 1, 0.3, 1] }}
        >
          {children}
        </motion.div>
      ) : (
        <div className={`max-w-[1200px] mx-auto px-4 md:px-6 ${innerClassName}`}>
          {children}
        </div>
      )}
    </section>
  )
}
