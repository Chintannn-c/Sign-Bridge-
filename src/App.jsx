import React, { useState, useCallback, useEffect } from 'react';
import { SignBridgeKiosk } from './components/SignBridgeKiosk';
import { SignBridgeSplash } from './components/SignBridgeSplash';
import { ErrorBoundary } from './components/ErrorBoundary';

function App() {
  const search = typeof window !== 'undefined' ? window.location.search : '';
  const isPreviewMode = search.includes('preview=splash') || search.includes('splash=true');
  const isDebug = search.includes('splashDebug=1') || isPreviewMode;

  const [showSplash, setShowSplash] = useState(true);
  const [appMounted, setAppMounted] = useState(false);

  useEffect(() => {
    if (import.meta.env.DEV) {
      window.previewSplash = () => setShowSplash(true);
    }
  }, []);

  const handleRevealStart = useCallback(() => {
    setAppMounted(true);
  }, []);

  const handleSplashFinish = useCallback(() => {
    setAppMounted(true);
    if (!isPreviewMode) {
      setShowSplash(false);
    }
  }, [isPreviewMode]);

  return (
    <ErrorBoundary>
      {appMounted && (
        <div className={`app-reveal-root${showSplash ? ' is-under-splash' : ''}`}>
          <SignBridgeKiosk />
        </div>
      )}
      {showSplash && (
        <SignBridgeSplash
          onRevealStart={handleRevealStart}
          onComplete={handleSplashFinish}
          debug={isDebug}
        />
      )}
    </ErrorBoundary>
  );
}

export default App;
