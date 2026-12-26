import React, { useState } from 'react';
import { Delete, Trash2, Volume2, PenLine, Hand, Clock, Send } from 'lucide-react';

export const SentenceBuilder = React.memo(({
  sentence,
  onUndo,
  onDelete,
  onClear,
  onAddSpace,
  onAIRefine,
  onSend,
  inactivityCountdown = null,
  autoSendEnabled = false,
  onToggleAutoSend = null,
  onCancelCountdown = null,
}) => {
  const [isRefining, setIsRefining] = useState(false);

  const handleSpeak = () => {
    if (sentence && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(sentence);
      utterance.rate = 0.95;
      window.speechSynthesis.speak(utterance);
    }
  };

  const handleRefineClick = async () => {
    if (!sentence || !onAIRefine || isRefining) return;
    setIsRefining(true);
    try {
      await onAIRefine(sentence);
    } finally {
      setIsRefining(false);
    }
  };

  const handleDeleteLast = onDelete || onUndo;

  return (
    <div className="draft-controls-wrap">
      {/* Animated Status Strip: Countdown */}
      {inactivityCountdown !== null && sentence ? (
        <div
          key="countdown-pill"
          role="status"
          aria-live="polite"
          className="draft-status-pill countdown-pill sb-pop-in"
        >
          <Clock size={13} aria-hidden="true" className="animate-spin" />
          <span>Auto-sending in <strong>{inactivityCountdown}s</strong></span>
          {onCancelCountdown && (
            <button
              type="button"
              onClick={onCancelCountdown}
              className="draft-pill-cancel-btn"
              title="Cancel countdown"
            >
              Cancel
            </button>
          )}
        </div>
      ) : null}

      {/* Clean, Balanced Action Toolbar */}
      <div className="draft-toolbar">
        {/* Left Action Group: Editing & Sending */}
        <div className="draft-toolbar-group">
          {onSend && (
            <button 
              type="button"
              className="draft-btn btn-send" 
              onClick={() => onSend(sentence)} 
              disabled={!sentence}
              title="Send message (Enter)"
            >
              <Send size={13} />
              <span>Send</span>
            </button>
          )}

          <button 
            type="button"
            className="draft-btn" 
            onClick={onAddSpace} 
            disabled={!sentence}
            title="Add space between words"
          >
            Space
          </button>

          <button 
            type="button"
            className="draft-btn" 
            onClick={handleDeleteLast} 
            disabled={!sentence} 
            title="Delete / Backspace last item"
          >
            <Delete size={13} />
            <span>Delete</span>
          </button>

          <button 
            type="button"
            className="draft-btn btn-danger" 
            onClick={onClear} 
            disabled={!sentence} 
            title="Clear draft"
          >
            <Trash2 size={13} />
            <span>Clear</span>
          </button>
        </div>

        {/* Right Action Group: Intelligence & Voice */}
        <div className="draft-toolbar-group">
          {onAIRefine && (
            <button 
              type="button"
              className="draft-btn btn-refine" 
              onClick={handleRefineClick} 
              disabled={!sentence || isRefining}
              title="Refine sentence with AI"
            >
              <PenLine size={13} aria-hidden="true" className={isRefining ? 'animate-spin' : ''} />
              <span>{isRefining ? 'Refining...' : 'AI Refine'}</span>
            </button>
          )}

          <button 
            type="button"
            className="draft-btn" 
            onClick={handleSpeak} 
            disabled={!sentence} 
            title="Speak aloud"
            aria-label="Speak sentence aloud"
          >
            <Volume2 size={13} aria-hidden="true" />
          </button>
          
          {onToggleAutoSend && (
            <button
              type="button"
              onClick={onToggleAutoSend}
              aria-pressed={autoSendEnabled}
              className={`draft-btn btn-toggle ${autoSendEnabled ? 'is-active' : ''}`}
              title="Toggle Hands-Free Auto-Send on Hand Drop"
            >
              <Hand size={12} aria-hidden="true" />
              <span>Auto-Send</span>
              {autoSendEnabled && <span className="draft-toggle-dot" />}
            </button>
          )}
        </div>
      </div>
    </div>
  );
});

SentenceBuilder.displayName = 'SentenceBuilder';