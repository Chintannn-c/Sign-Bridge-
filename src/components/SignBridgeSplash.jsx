import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import './SignBridgeSplash.css';

const LETTERS = ['S', 'I', 'G', 'N', 'B', 'R', 'I', 'D', 'G', 'E'];

// Single lightweight bubble layer (0 on mobile/low-end) to stay strictly under 10 GPU layers
const BUBBLES_DESKTOP = [
  { x: '14%', y: '78%', size: 6 },
  { x: '34%', y: '85%', size: 10 },
  { x: '58%', y: '82%', size: 12 },
  { x: '78%', y: '75%', size: 7 },
  { x: '89%', y: '86%', size: 9 },
];

const REDUCED_TOTAL_MS = 1200;
const REDUCED_REVEAL_MS = 400;
const FONT_TIMEOUT_MS = 600;
const ZOOM_START_RATIO = 0.86; // Mount app after wordmark fade-out so zoom never hitches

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
  const bubbles = useMemo(() => {
    if (isReduced || caps.initialLite || caps.isMobile) return [];
    return BUBBLES_DESKTOP;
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

      {/* Minimal radial blobs + single bubble layer (<= 10 total compositor layers) */}
      <div className="sb-bg-layer" aria-hidden="true">
        <div className="sb-blob sb-blob-sage" />
        <div className="sb-blob sb-blob-tan" />
        {bubbles.length > 0 && (
          <div className="sb-bubble-layer">
            {bubbles.map((b, bi) => (
              <span
                key={bi}
                className="sb-bubble"
                style={{ left: b.x, top: b.y, width: `${b.size}px`, height: `${b.size}px` }}
              />
            ))}
          </div>
        )}
      </div>

      <div className="sb-vignette" aria-hidden="true" />

      <div className="sb-zoom-stage">
        <div className="sb-brand-lockup">
          <div className="sb-wordmark-zoom">
            <div className="sb-wordmark-settle">
              <div className="sb-wordmark" aria-hidden="true">
                {LETTERS.map((char, idx) => (
                  <span
                    key={idx}
                    className="sb-letter-mask"
                    style={{ '--char-index': idx }}
                  >
                    <span className="sb-letter-slot">
                      <span className="sb-glyph-base">{char}</span>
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
            {!isLite && (
              <div className="sb-underline-dot-track" data-hide-on-end="true">
                <span className="sb-underline-dot" />
              </div>
            )}
          </div>

          <div className="sb-tagline" aria-hidden="true">
            BRIDGING SIGNS &amp; SPEECH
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
