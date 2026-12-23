import { useId, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { ChevronDown } from 'lucide-react'
import type { EmotionAnalysis } from '../../shared/contracts'
import { hasVisibleAnalysis, useApp } from './store'
import { ease, smooth, spring } from './motion'
import css from './app.module.css'

type Source = 'fusion' | 'acoustic' | 'semantic'

const META: Record<string, { zh: string; color: string; tint: string }> = {
  happy: { zh: '开心', color: '#d48617', tint: 'rgba(212, 134, 23, 0.13)' },
  sad: { zh: '难过', color: '#4573dc', tint: 'rgba(69, 115, 220, 0.13)' },
  angry: { zh: '愤怒', color: '#d14b53', tint: 'rgba(209, 75, 83, 0.13)' },
  neutral: { zh: '平静', color: '#5f708b', tint: 'rgba(95, 112, 139, 0.13)' },
  surprised: { zh: '惊讶', color: '#795be0', tint: 'rgba(121, 91, 224, 0.13)' },
  disgusted: { zh: '厌恶', color: '#2e9373', tint: 'rgba(46, 147, 115, 0.13)' },
  fearful: { zh: '恐惧', color: '#9155b2', tint: 'rgba(145, 85, 178, 0.13)' },
  uncertain: { zh: '不确定', color: '#79869d', tint: 'rgba(121, 134, 157, 0.13)' },
}

const metaOf = (label: string) =>
  META[label] ?? { zh: label, color: '#5f708b', tint: 'rgba(95, 112, 139, 0.13)' }

const pct = (value: number) => `${Math.round(value * 100)}%`
const pct1 = (value: number) => `${(value * 100).toFixed(1)}%`

const collapseMotion = {
  initial: { opacity: 0, height: 0 },
  animate: { opacity: 1, height: 'auto' },
  exit: { opacity: 0, height: 0 },
  transition: { duration: 0.26, ease },
}

function conflictState(score: number, comparable: boolean) {
  if (!comparable) return { label: '单分支', tone: 'muted' as const, ratio: 0 }
  const ratio = Math.max(0, Math.min(1, score / Math.LN2))
  if (score >= 0.35) return { label: '高冲突', tone: 'warn' as const, ratio }
  if (score >= 0.15) return { label: '有分歧', tone: 'mid' as const, ratio }
  return { label: '一致', tone: 'ok' as const, ratio }
}

export function EmotionPanel({
  analysis,
  defaultOpen = true,
}: {
  analysis: EmotionAnalysis
  defaultOpen?: boolean
}) {
  const display = useApp((s) => s.display)
  const [open, setOpen] = useState(defaultOpen)
  const [source, setSource] = useState<Source>('fusion')
  const tabGroup = useId()

  if (!hasVisibleAnalysis(display)) return null

  const { labels, acoustic, semantic, fusion } = analysis
  const primaryLabel = fusion.is_uncertain ? 'uncertain' : fusion.label
  const primaryMeta = metaOf(primaryLabel)
  const comparable = acoustic.available && semantic.available
  const conflict = conflictState(fusion.conflict_score, comparable)

  const sources: { key: Source; label: string; probs: number[] | null }[] = [
    { key: 'fusion', label: '融合', probs: fusion.probabilities },
    { key: 'acoustic', label: '声学', probs: acoustic.probabilities },
    { key: 'semantic', label: '语义', probs: semantic.probabilities },
  ]
  const activeSource =
    sources.find((s) => s.key === source && s.probs !== null) ??
    sources.find((s) => s.probs !== null) ??
    sources[0]
  const probs = activeSource.probs
  const argmaxIdx = probs ? probs.indexOf(Math.max(...probs)) : -1

  const weightTotal = fusion.acoustic_weight + fusion.text_weight
  const hasWeights = weightTotal > 0

  return (
    <motion.div
      {...collapseMotion}
      className={css.analysisOuter}
      data-testid="emotion-panel"
    >
      <div className={css.analysis}>
        <button
          type="button"
          className={css.analysisHead}
          aria-expanded={open}
          onClick={() => setOpen((v) => !v)}
        >
          <span className={css.analysisPrimary}>
            <i style={{ background: primaryMeta.color }} />
            <strong>{primaryMeta.zh}</strong>
            {!fusion.is_uncertain && fusion.probabilities && (
              <em className={css.num}>{pct(fusion.confidence)}</em>
            )}
            {fusion.is_uncertain && (
              <span className={css.pill} data-tone="warn">
                {fusion.probabilities === null ? '无可用分支' : '低置信 / 冲突'}
              </span>
            )}
            {!fusion.is_uncertain && comparable && conflict.tone !== 'ok' && (
              <span className={css.pill} data-tone={conflict.tone}>
                {conflict.label}
              </span>
            )}
          </span>
          <span className={css.chevron} data-open={open}>
            <ChevronDown size={15} />
          </span>
        </button>

        <AnimatePresence initial={false}>
          {open && (
            <motion.div {...collapseMotion} className={css.analysisBody}>
              <div className={css.analysisInner}>
                <AnimatePresence initial={false}>
                  {display.uncertainty && (
                    <motion.div
                      key="uncertainty"
                      {...collapseMotion}
                      className={css.moduleWrap}
                      data-testid="module-uncertainty"
                    >
                      <div className={css.modulePad}>
                        <div className={css.statusStrip}>
                          <div className={css.statusCell}>
                            <span className={css.k}>置信状态</span>
                            <span
                              className={css.stateTag}
                              data-tone={fusion.is_uncertain ? 'warn' : 'ok'}
                            >
                              <i />
                              {fusion.is_uncertain ? '不确定' : '可信'}
                            </span>
                            {fusion.probabilities !== null && (
                              <span className={css.num}>{pct(fusion.confidence)}</span>
                            )}
                          </div>
                          <div className={css.statusCell}>
                            <span className={css.k}>模态冲突</span>
                            {comparable ? (
                              <>
                                <div className={css.meterTrack} aria-hidden>
                                  <motion.div
                                    className={css.meterFill}
                                    data-tone={conflict.tone}
                                    initial={false}
                                    animate={{ scaleX: conflict.ratio }}
                                    transition={smooth}
                                  />
                                </div>
                                <span className={css.num}>{fusion.conflict_score.toFixed(2)}</span>
                                <span className={css.stateTag} data-tone={conflict.tone}>
                                  {conflict.label}
                                </span>
                              </>
                            ) : (
                              <span className={css.mutedVal}>单分支</span>
                            )}
                          </div>
                        </div>
                      </div>
                    </motion.div>
                  )}

                  {display.branches && (
                    <motion.div
                      key="branches"
                      {...collapseMotion}
                      className={css.moduleWrap}
                      data-testid="module-branches"
                    >
                      <div className={css.modulePad}>
                        <div className={css.branches}>
                          {(
                            [
                              { key: 'acoustic', title: '声学', data: acoustic },
                              { key: 'semantic', title: '语义', data: semantic },
                            ] as const
                          ).map(({ key, title, data }) => {
                            const m = metaOf(data.label)
                            return (
                              <div
                                key={key}
                                className={css.branchCard}
                                data-branch={key}
                                data-available={data.available}
                              >
                                <span className={css.k}>{title}</span>
                                {data.available ? (
                                  <div className={css.branchVal}>
                                    <span
                                      className={css.emoTag}
                                      style={{ color: m.color, background: m.tint }}
                                    >
                                      {m.zh}
                                    </span>
                                    <strong className={css.num}>{pct(data.confidence)}</strong>
                                    <span className={css.latency}>
                                      {Math.round(data.latency_ms)} ms
                                    </span>
                                  </div>
                                ) : (
                                  <span className={css.mutedVal}>不可用</span>
                                )}
                              </div>
                            )
                          })}
                        </div>
                      </div>
                    </motion.div>
                  )}

                  {display.weights && (
                    <motion.div
                      key="weights"
                      {...collapseMotion}
                      className={css.moduleWrap}
                      data-testid="module-weights"
                    >
                      <div className={css.modulePad}>
                        <div className={css.weightBox}>
                          <div className={css.moduleHead}>
                            <span className={css.k}>融合权重</span>
                            {hasWeights ? (
                              <span className={css.weightLegend}>
                                <span>
                                  <i className={css.dotAcoustic} />
                                  声学 <b className={css.num}>{pct(fusion.acoustic_weight)}</b>
                                </span>
                                <span>
                                  <i className={css.dotSemantic} />
                                  语义 <b className={css.num}>{pct(fusion.text_weight)}</b>
                                </span>
                              </span>
                            ) : (
                              <span className={css.mutedVal}>无权重</span>
                            )}
                          </div>
                          <div className={css.weightTrack} aria-hidden>
                            {hasWeights && (
                              <>
                                <motion.div
                                  className={css.weightAcoustic}
                                  initial={false}
                                  animate={{ width: `${fusion.acoustic_weight * 100}%` }}
                                  transition={smooth}
                                />
                                <motion.div
                                  className={css.weightSemantic}
                                  initial={false}
                                  animate={{ width: `${fusion.text_weight * 100}%` }}
                                  transition={smooth}
                                />
                              </>
                            )}
                          </div>
                        </div>
                      </div>
                    </motion.div>
                  )}

                  {display.probabilities && (
                    <motion.div
                      key="probabilities"
                      {...collapseMotion}
                      className={css.moduleWrap}
                      data-testid="module-probabilities"
                    >
                      <div className={css.modulePad}>
                        <div className={css.probBox}>
                          <div className={css.moduleHead}>
                            <span className={css.k}>七类情绪概率</span>
                            <div className={css.tabs} role="tablist" aria-label="概率来源">
                              {sources.map((item) => {
                                const selected = activeSource.key === item.key
                                return (
                                  <button
                                    key={item.key}
                                    type="button"
                                    role="tab"
                                    aria-selected={selected}
                                    disabled={item.probs === null}
                                    className={css.tab}
                                    onClick={() => setSource(item.key)}
                                  >
                                    {selected && (
                                      <motion.span
                                        layoutId={tabGroup}
                                        className={css.tabBg}
                                        transition={spring}
                                      />
                                    )}
                                    <span>{item.label}</span>
                                  </button>
                                )
                              })}
                            </div>
                          </div>
                          {probs ? (
                            <div className={css.probList}>
                              {labels.map((label, idx) => {
                                const value = probs[idx] ?? 0
                                const m = metaOf(label)
                                const top = idx === argmaxIdx
                                return (
                                  <div key={label} className={css.probRow} data-top={top}>
                                    <span className={css.probLabel}>{m.zh}</span>
                                    <div className={css.probTrack}>
                                      <motion.div
                                        className={css.probFill}
                                        style={{
                                          background: m.color,
                                          opacity: top ? 0.92 : 0.4,
                                        }}
                                        initial={{ scaleX: 0 }}
                                        animate={{
                                          scaleX: Math.max(value, value > 0 ? 0.012 : 0),
                                        }}
                                        transition={{ duration: 0.34, ease }}
                                      />
                                    </div>
                                    <span className={css.probVal}>{pct1(value)}</span>
                                  </div>
                                )
                              })}
                            </div>
                          ) : (
                            <div className={css.mutedVal}>暂无概率分布</div>
                          )}
                        </div>
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </motion.div>
  )
}
