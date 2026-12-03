import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import './SignBridgeSplash.css';

const LETTERS = [
  { char: 'S', anim: 's', group: 'a' },
  { char: 'I', anim: 'i1', group: 'b' },
  { char: 'G', anim: 'g1', group: 'c' },
  { char: 'N', anim: 'n', group: 'a' },
  { char: 'B', anim: 'b', group: 'b' },
  { char: 'R', anim: 'r', group: 'c' },
  { char: 'I', anim: 'i2', group: 'a' },
  { char: 'D', anim: 'd', group: 'b' },
  { char: 'G', anim: 'g2', group: 'c' },
  { char: 'E', anim: 'e', group: 'b' },
];

// Grouped into 3 animated sky/bubble layers to stay strictly within the 12-layer budget
const BUBBLE_GROUPS_DESKTOP = [
  [
    { x: '12%', y: '78%', size: 6 },
    { x: '56%', y: '86%', size: 13 },
    { x: '84%', y: '72%', size: 8 },
  ],
  [
    { x: '25%', y: '88%', size: 11 },
    { x: '68%', y: '74%', size: 7 },
    { x: '91%', y: '84%', size: 10 },
  ],
  [
    { x: '39%', y: '82%', size: 5 },
    { x: '76%', y: '90%', size: 12 },
  ],
];

const REDUCED_TOTAL_MS = 1200;
const REDUCED_REVEAL_MS = 400;
const FONT_TIMEOUT_MS = 600;
const ZOOM_START_RATIO = 0.70; // 2.8s at 4000ms

function detectDeviceCapabilities() {
  if (typeof window === 'undefined') {
    return { isMobile: false, isLowEnd: false, initialLite: false };
  }
  const isMobile = window.innerWidth < 480;
  const isLowEnd =
    (typeof navigator.hardwareConcurrency === 'number' && navigator.hardwareConcurrency <= 4) ||
    (typeof navigator.deviceMemory === 'number' && navigator.deviceMemory <= 4);
  const saveData = Boolean(navigator.connection?.saveData);
  const reducedData = Boolean(window.matchMedia?.('(prefers-reduced-data: reduce)').matches);
  return {
    isMobile,
    isLowEnd,
    initialLite: isLowEnd || saveData || reducedData,
  };
}

export const SignBridgeSplash = React.memo(({
  onComplete,
  onRevealStart,
  durationMs = 4000,
  respectReducedMotion = true,
  debug = false,
}) => {
  const isReduced =
    respectReducedMotion &&
    typeof window !== 'undefined' &&
    Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)').matches);

  const caps = useMemo(detectDeviceCapabilities, []);
  const bubbleGroups = useMemo(() => {
    if (isReduced || caps.initialLite) return [];
    if (caps.isMobile) return BUBBLE_GROUPS_DESKTOP.map((g) => g.slice(0, 1));
    return BUBBLE_GROUPS_DESKTOP;
  }, [caps.initialLite, caps.isMobile, isReduced]);

  const [runKey, setRunKey] = useState(0);
  const [ready, setReady] = useState(isReduced);
  const [runtimeLite, setRuntimeLite] = useState(caps.initialLite);

  const isLite = !isReduced && runtimeLite;
  const effectiveDurationMs = isReduced ? REDUCED_TOTAL_MS : durationMs;

  const rootRef = useRef(null);
  const onCompleteRef = useRef(onComplete);
  const onRevealStartRef = useRef(onRevealStart);
  onCompleteRef.current = onComplete;
  onRevealStartRef.current = onRevealStart;

  const revealedRef = useRef(false);
  const completedRef = useRef(false);

  const fireRevealOnce = useCallback(() => {
    if (!revealedRef.current) {
      revealedRef.current = true;
      onRevealStartRef.current?.();
    }
  }, []);

  const fireCompleteOnce = useCallback(() => {
    fireRevealOnce();
    if (!completedRef.current) {
      completedRef.current = true;
      onCompleteRef.current?.();
    }
  }, [fireRevealOnce]);

  // Gate timeline start until fonts resolve (600ms cap) + 2 requestAnimationFrame layer commits
  useEffect(() => {
    if (isReduced) {
      setReady(true);
      return undefined;
    }

    let cancelled = false;
    let raf1 = null;
    let raf2 = null;
    let fontSettled = false;

    const commitLayers = () => {
      if (cancelled || fontSettled) return;
      fontSettled = true;
      raf1 = requestAnimationFrame(() => {
        if (cancelled) return;
        raf2 = requestAnimationFrame(() => {
          if (!cancelled) setReady(true);
        });
      });
    };

    const fontTimeout = setTimeout(commitLayers, FONT_TIMEOUT_MS);
    if (typeof document !== 'undefined' && document.fonts?.ready) {
      document.fonts.ready.then(commitLayers).catch(commitLayers);
    } else {
      commitLayers();
    }

    return () => {
      cancelled = true;
      clearTimeout(fontTimeout);
      if (raf1) cancelAnimationFrame(raf1);
      if (raf2) cancelAnimationFrame(raf2);
    };
  }, [isReduced, runKey]);

  // First-600ms adaptive frame-time check (read-only timestamps, no DOM writes inside probe)
  useEffect(() => {
    if (!ready || isReduced || runtimeLite) return undefined;
    let cancelled = false;
    let rafId = null;
    let startTs = null;
    let lastTs = null;
    let frames = 0;

    const sample = (now) => {
      if (cancelled) return;
      if (startTs === null) {
        startTs = now;
        lastTs = now;
        rafId = requestAnimationFrame(sample);
        return;
      }
      frames += 1;
      lastTs = now;
      if (now - startTs < 600) {
        rafId = requestAnimationFrame(sample);
      } else if (frames >= 4 && (lastTs - startTs) / frames > 20) {
        setRuntimeLite(true);
      }
    };

    rafId = requestAnimationFrame(sample);
    return () => {
      cancelled = true;
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, [ready, isReduced, runtimeLite, runKey]);

  // Schedule onRevealStart + hard completion fallback (animationend removes cleanly on opacity 0)
  useEffect(() => {
    if (!ready) return undefined;
    const revealTargetMs = isReduced
      ? REDUCED_REVEAL_MS
      : Math.round(effectiveDurationMs * ZOOM_START_RATIO);

    const revealTimer = setTimeout(fireRevealOnce, revealTargetMs);
    const fallbackDoneTimer = setTimeout(fireCompleteOnce, effectiveDurationMs + 120);

    return () => {
      clearTimeout(revealTimer);
      clearTimeout(fallbackDoneTimer);
    };
  }, [effectiveDurationMs, fireCompleteOnce, fireRevealOnce, isReduced, ready, runKey]);

  // Delegated animationend handler: unmount on root dissolve and demote finished elements
  const handleAnimationEnd = useCallback((e) => {
    if (e.target === rootRef.current && (e.animationName === 'sbOverlayDissolve' || e.animationName === 'sbReducedOverlay')) {
      fireCompleteOnce();
      return;
    }
    if (e.target?.dataset?.hideOnEnd === 'true') {
      e.target.style.visibility = 'hidden';
      e.target.style.willChange = 'auto';
    }
  }, [fireCompleteOnce]);

  const handleReplay = () => {
    revealedRef.current = false;
    completedRef.current = false;
    setRuntimeLite(caps.initialLite);
    setReady(isReduced);
    setRunKey((k) => k + 1);
  };

  return (
    <div
      ref={rootRef}
      key={runKey}
      className={`sb-splash-root${isReduced ? ' is-reduced' : ''}${isLite ? ' is-lite' : ''}${ready ? ' is-active' : ' is-waiting'}`}
      style={{ '--splash-duration': `${effectiveDurationMs}ms` }}
      onAnimationEnd={handleAnimationEnd}
      role="status"
      aria-live="polite"
      aria-label="SignBridge"
    >
      <span className="sb-sr-only">SignBridge</span>

      {/* Pre-softened radial background blobs & grouped bubbles (<= 5 layers) */}
      <div className="sb-bg-layer" aria-hidden="true">
        <div className="sb-blob sb-blob-sage" />
        <div className="sb-blob sb-blob-tan" />
        {!caps.isLowEnd && <div className="sb-blob sb-blob-white" />}
        {bubbleGroups.map((group, gi) => (
          <div key={gi} className={`sb-bubble-layer sb-bubble-layer-${gi}`}>
            {group.map((b, bi) => (
              <span
                key={bi}
                className="sb-bubble"
                style={{ left: b.x, top: b.y, width: `${b.size}px`, height: `${b.size}px` }}
              />
            ))}
          </div>
        ))}
      </div>

      <div className="sb-vignette" aria-hidden="true" />
      {!isLite && <div className="sb-speed-ring" data-hide-on-end="true" aria-hidden="true" />}
      {!isLite && <div className="sb-bloom" data-hide-on-end="true" aria-hidden="true" />}

      <div className="sb-dolly-stage">
        <div className="sb-zoom-stage">
          <div className="sb-brand-lockup">
            <div className="sb-wordmark-zoom">
              <div className="sb-wordmark-settle">
                <div className="sb-wordmark" aria-hidden="true">
                  {!isLite && <div className="sb-wordmark-depth">SIGNBRIDGE</div>}
                  {!isLite && <div className="sb-wordmark-preblur">SIGNBRIDGE</div>}

                  {LETTERS.map(({ char, anim, group }, idx) => (
                    <span
                      key={idx}
                      className={`sb-letter-spread sb-float-group-${group}`}
                      style={{ '--char-index': idx, '--spread': idx - 4.5 }}
                    >
                      {!isLite && (
                        <span
                          className={`sb-letter-ghost sb-anim-${anim}`}
                          data-hide-on-end="true"
                        >
                          {char}
                        </span>
                      )}

                      <span className={`sb-letter-slot sb-anim-${anim} sb-accent-${anim}`}>
                        <span className="sb-letter-lift">
                          {anim === 'd' ? (
                            <span className="sb-d-curtain">
                              <span className="sb-d-inner sb-glyph-base">{char}</span>
                            </span>
                          ) : (
                            <span className="sb-glyph-base">{char}</span>
                          )}
                          <span className="sb-glyph-sage-clip" data-hide-on-end="true">
                            <span className="sb-glyph-sage">{char}</span>
                          </span>
                        </span>
                        {!isLite && anim === 'i1' && (
                          <span className="sb-i1-bubbles" data-hide-on-end="true">
                            <span className="sb-i1-dot sb-i1-dot-a" />
                            <span className="sb-i1-dot sb-i1-dot-b" />
                          </span>
                        )}
                      </span>
                    </span>
                  ))}

                  {!isLite && (
                    <div className="sb-sweep-track" data-hide-on-end="true">
                      <div className="sb-sweep-band" />
                    </div>
                  )}
                </div>
              </div>
            </div>

            <div className="sb-underline-wrap" aria-hidden="true">
              <div className="sb-underline" />
              {!isLite && <span className="sb-underline-dot" data-hide-on-end="true" />}
            </div>
          </div>
        </div>
      </div>

      {debug && (
        <div className="sb-debug-controls">
          <button type="button" className="sb-debug-btn" onClick={handleReplay}>
            Replay
          </button>
          <button type="button" className="sb-debug-btn" onClick={fireCompleteOnce}>
            Skip
          </button>
        </div>
      )}
    </div>
  );
});

SignBridgeSplash.displayName = 'SignBridgeSplash';

export default SignBridgeSplash;
