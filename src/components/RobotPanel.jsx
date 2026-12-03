import React, { useState, useEffect, useRef, useCallback } from 'react';
import { Trash2, Bot, User, ChevronDown, Keyboard, Send, BookOpen, Eye, EyeOff, Mic, MicOff } from 'lucide-react';
const GestureReferenceSheet = React.lazy(() =>
  import('./GestureReferenceSheet').then(m => ({ default: m.GestureReferenceSheet }))
);

const MessageBubble = React.memo(({ msg }) => {
  const isHuman = msg.sender === 'human';
  return (
    <div className={`chat-bubble-row ${isHuman ? 'row-human' : 'row-robot'}`}>
      <div className="chat-avatar">
        {isHuman ? <User size={14} /> : <Bot size={14} />}
      </div>
      <div className="chat-bubble">
        <div className="chat-sender-name">
          {isHuman ? 'YOU' : 'SIGN-BRIDGE'}
        </div>
        <div className="chat-bubble-text">{msg.text}</div>
        <div className="chat-timestamp">{msg.timestamp}</div>
      </div>
    </div>
  );
});
MessageBubble.displayName = 'MessageBubble';

/**
 * RobotPanel Component - Right Panel Card ("SIGN-BRIDGE")
 * Gesture Detection Chat Thread with embedded in-card Gesture Reference Guide split view.
 */
export const RobotPanel = React.memo(({
  messages = [],
  fullText = '',
  streamingText = '',
  isActive = false,
  isStreaming = false,
  onSendMessage,
  onClear
}) => {
  const [inputVal, setInputVal] = useState('');
  const [showKeyboard, setShowKeyboard] = useState(false);
  const [isSheetOpen, setIsSheetOpen] = useState(false);
  const [showActions, setShowActions] = useState(true);
  const [showScrollBottom, setShowScrollBottom] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const scrollContainerRef = useRef(null);
  const chatEndRef = useRef(null);
  const recognitionRef = useRef(null);

  // Initialize Web Speech API for voice input
  const toggleSpeechRecognition = useCallback(() => {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      console.warn("Speech recognition is not supported in this browser. Please use Chrome or Edge.");
      return;
    }

    if (isListening) {
      recognitionRef.current?.stop();
      setIsListening(false);
      return;
    }

    try {
      const recognition = new SpeechRecognition();
      recognition.lang = 'en-IN';
      recognition.continuous = false;
      recognition.interimResults = false;

      recognition.onstart = () => setIsListening(true);
      recognition.onresult = (event) => {
        const transcript = event.results?.[0]?.[0]?.transcript;
        if (transcript) {
          setInputVal(transcript);
          setShowKeyboard(true);
          if (onSendMessage) {
            onSendMessage(transcript, 'robot');
          }
        }
      };
      recognition.onerror = () => setIsListening(false);
      recognition.onend = () => setIsListening(false);

      recognitionRef.current = recognition;
      recognition.start();
    } catch (err) {
      console.warn('Speech recognition init failed:', err);
      setIsListening(false);
    }
  }, [isListening, onSendMessage]);

  useEffect(() => {
    return () => {
      if (recognitionRef.current) recognitionRef.current.abort();
    };
  }, []);

  // Calculate active word being fingerspelled
  const safeFullText = fullText || '';
  const safeStreamingText = streamingText || '';
  const words = safeFullText ? safeFullText.split(' ') : [];
  const currentWordIndex = Math.min(
    Math.floor((safeStreamingText.length / (safeFullText.length || 1)) * words.length),
    words.length - 1
  );
  const currentWord = words[currentWordIndex] || words[0] || '';

  // Auto-scroll chat thread smoothly only on new finalized messages
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // Instant scroll during active typewriter streaming to prevent smooth-scroll thrashing & reflows
  useEffect(() => {
    if (streamingText && scrollContainerRef.current) {
      scrollContainerRef.current.scrollTop = scrollContainerRef.current.scrollHeight;
    }
  }, [streamingText]);

  // Monitor scroll position to show/hide "Scroll to Bottom" button
  const handleScroll = () => {
    if (!scrollContainerRef.current) return;
    const { scrollTop, scrollHeight, clientHeight } = scrollContainerRef.current;
    const isAtBottom = scrollHeight - scrollTop - clientHeight < 50;
    setShowScrollBottom(!isAtBottom);
  };

  const scrollToBottom = (e) => {
    if (e) e.stopPropagation();
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  const handleSend = (e) => {
    if (e) e.preventDefault();
    if (inputVal.trim() && onSendMessage) {
      onSendMessage(inputVal.trim());
      setInputVal('');
      setShowKeyboard(false);
    }
  };

  return (
    <div
      className={`panel-card right-card ${isActive ? 'active-panel' : ''} ${isSheetOpen ? 'has-split-sheet' : ''}`}
    >
      {/* Card Header Strip */}
      <div className="card-header">
        <div className="card-label robot-label">
          <Bot size={16} style={{ color: '#6E7F6B' }} />
          <span>SIGN-BRIDGE CHAT UI</span>
          {isStreaming ? (
            <div className="robot-waveform-equalizer" title="AI Voice/Signing Stream">
              <span className="robot-wave-bar" />
              <span className="robot-wave-bar" />
              <span className="robot-wave-bar" />
              <span className="robot-wave-bar" />
            </div>
          ) : (
            isActive && <span className="listening-dot" />
          )}
        </div>
        <div className="chat-header-actions" onClick={e => e.stopPropagation()}>
          {showActions && (
            <div
              key="header-action-buttons"
              className="sb-fade-in"
              style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}
            >
              <button
                className={`chat-action-btn ${isSheetOpen ? 'is-active-toggle' : ''}`}
                onClick={() => setIsSheetOpen(prev => !prev)}
                title={isSheetOpen ? 'Hide Gesture Guide' : 'Learn Gestures'}
              >
                <BookOpen size={15} />
              </button>
              <button
                className={`chat-action-btn ${showKeyboard ? 'is-active-toggle' : ''}`}
                onClick={() => setShowKeyboard(prev => !prev)}
                title={showKeyboard ? 'Hide Input' : 'Type Message'}
              >
                <Keyboard size={15} />
              </button>
              <button
                className={`chat-action-btn ${isListening ? 'is-active-toggle' : ''}`}
                onClick={toggleSpeechRecognition}
                title={isListening ? 'Stop listening' : 'Voice Input (Speak to Sign)'}
                style={isListening ? { color: '#ef4444', borderColor: 'rgba(239, 68, 68, 0.4)', background: 'rgba(239, 68, 68, 0.12)' } : {}}
              >
                {isListening ? <MicOff size={15} /> : <Mic size={15} />}
              </button>
              {onClear && (
                <button
                  className="chat-action-btn"
                  onClick={onClear}
                  title="Clear Chat History"
                >
                  <Trash2 size={15} />
                </button>
              )}
            </div>
          )}

          {/* Single Toggle Button to Hide / Unhide All Action Buttons */}
          <button
            className={`chat-action-btn toggle-actions-btn ${!showActions ? 'is-active-toggle' : ''}`}
            onClick={() => setShowActions(prev => !prev)}
            title={showActions ? "Hide action buttons" : "Unhide action buttons"}
          >
            {showActions ? <EyeOff size={15} /> : <Eye size={15} />}
          </button>
        </div>

      </div>


      {/* Chat UI Thread Container */}
      <div className={`chat-thread-container ${isSheetOpen ? 'is-split-thread' : ''}`}>
        {/* Scrollable Conversation Messages List */}
        <div
          className="chat-messages-scroll"
          ref={scrollContainerRef}
          onScroll={handleScroll}
          onClick={e => e.stopPropagation()}
        >
          {messages.length === 0 && !isStreaming && (
            <div
              className="sb-fade-up"
              style={{
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                height: '100%',
                minHeight: '220px',
                padding: '2rem 1rem',
                textAlign: 'center',
                userSelect: 'none',
                color: 'var(--text-espresso)'
              }}
            >
              {/* Native Rounded Avatar matching Chat UI */}
              <div 
                style={{
                  width: '42px',
                  height: '42px',
                  borderRadius: '50%',
                  background: 'var(--bg-secondary, #FAF8F5)',
                  border: '1.5px solid var(--accent-camel, #C8AD93)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  marginBottom: '0.85rem',
                  color: 'var(--accent-sage, #6E7F6B)',
                  boxShadow: '0 2px 8px rgba(45, 42, 38, 0.04)'
                }}
              >
                <Bot size={22} />
              </div>

              {/* Native Header */}
              <div 
                style={{ 
                  fontSize: '1rem', 
                  fontWeight: 600, 
                  color: 'var(--text-espresso)', 
                  marginBottom: '0.25rem'
                }}
              >
                Ready for Live Dialogue
              </div>

              {/* Subtitle */}
              <div 
                style={{ 
                  fontSize: '0.82rem', 
                  color: 'var(--text-muted, #6A6A67)', 
                  lineHeight: 1.5,
                  maxWidth: '290px',
                  marginBottom: '1.1rem'
                }}
              >
                Sign with your camera or select a sample prompt to start:
              </div>

              {/* Native Suggestion Chips matching app action buttons */}
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', justifyContent: 'center', maxWidth: '320px' }}>
                {[
                  { text: 'Namaste! How can I help you?', label: 'Namaste' },
                  { text: 'How are you?', label: 'How are you?' },
                  { text: 'Where is the washroom?', label: 'Where is the washroom?' },
                ].map((chip, idx) => (
                  <button
                    key={idx}
                    type="button"
                    className="suggestion-chip"
                    onClick={() => onSendMessage && onSendMessage(chip.text, 'human')}
                  >
                    {chip.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages
            .filter((msg) => !msg.text?.includes('robotic hands') && !msg.text?.includes('Arduino not connected'))
            .map((msg) => (
              <MessageBubble key={msg.id} msg={msg} />
            ))}

          {/* Active Live Streaming Typewriter Message */}
          {isStreaming && (
            <div className={`chat-bubble-row ${isActive ? 'row-robot' : 'row-human'} is-streaming-row`}>
              <div className="chat-avatar">
                {isActive ? <Bot size={14} /> : <User size={14} />}
              </div>
              <div className="chat-bubble streaming-bubble">
                <div className="chat-sender-name">
                  {isActive ? 'SIGN-BRIDGE' : 'YOU'}
                  <span className="live-typing-pill">Translating...</span>
                </div>
                <div className="chat-bubble-text">
                  {streamingText || fullText}
                  <span className="streaming-cursor-teal" />
                </div>
              </div>
            </div>
          )}

          <div ref={chatEndRef} />
        </div>

        {/* Floating Scroll to Bottom Button */}
        {showScrollBottom && (
          <button
            className="scroll-bottom-btn"
            onClick={scrollToBottom}
            title="Scroll to latest message"
          >
            <ChevronDown size={14} />
            <span>Latest</span>
          </button>
        )}

        {/* Animated Fingerspelling Tile Row for Active Word */}
        {currentWord && isStreaming && (
          <div className="letter-tiles-wrapper" onClick={e => e.stopPropagation()}>
            <div className="tiles-label">FINGERSPELLING LANDMARKS:</div>
            <div className="letter-tiles-row">
              {currentWord.split('').map((char, idx) => {
                const lastSpace = (streamingText || '').lastIndexOf(' ');
                const activeWordPrefix = lastSpace >= 0 ? (streamingText || '').slice(lastSpace + 1) : (streamingText || '');
                const activeCharIdx = Math.max(0, activeWordPrefix.length - 1);
                const isCurrentTile = idx === activeCharIdx;
                return (
                  <div
                    key={`${currentWord}-${char}-${idx}`}
                    style={{ animationDelay: `${idx * 20}ms` }}
                    className={`letter-tile sb-pop-in ${isCurrentTile ? 'active-letter' : ''}`}
                  >
                    {char.toUpperCase()}
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Modern Rounded Pill Keyboard Input Bar */}
        {showKeyboard && (
          <div
            className="sb-fade-up"
            style={{
              zIndex: 25,
              marginTop: '0.5rem',
              width: '100%'
            }}
            onClick={e => e.stopPropagation()}
          >
              <form 
                onSubmit={handleSend}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.5rem',
                  background: '#FFFFFF',
                  border: '1.5px solid rgba(200, 173, 147, 0.5)',
                  borderRadius: '9999px',
                  padding: '0.35rem 0.45rem 0.35rem 1.25rem',
                  boxShadow: '0 4px 16px -2px rgba(45, 42, 38, 0.08), 0 2px 6px rgba(0, 0, 0, 0.02)',
                  transition: 'border-color 0.2s, box-shadow 0.2s'
                }}
              >
                <input
                  type="text"
                  placeholder="Type your message..."
                  value={inputVal}
                  onChange={e => setInputVal(e.target.value)}
                  autoFocus
                  style={{
                    flex: 1,
                    background: 'transparent',
                    border: 'none',
                    outline: 'none',
                    fontSize: '0.88rem',
                    fontWeight: 450,
                    color: 'var(--text-espresso, #2D2A26)',
                    fontFamily: 'var(--font-family)'
                  }}
                />
                <button
                  type="button"
                  onClick={toggleSpeechRecognition}
                  title={isListening ? 'Stop listening' : 'Voice input'}
                  className={`pill-voice-btn ${isListening ? 'is-listening' : ''}`}
                >
                  {isListening ? <MicOff size={15} /> : <Mic size={15} />}
                </button>
                <button 
                  type="submit" 
                  title="Send message"
                  disabled={!inputVal.trim()}
                  className="pill-send-btn"
                >
                  <Send size={15} style={{ transform: 'translateX(1px)' }} />
                </button>
              </form>
            </div>
        )}
      </div>

      {/* Embedded In-Card Gesture Reference Panel (Splits Right Panel into top/bottom half) */}
      {isSheetOpen && (
        <React.Suspense fallback={null}>
          <GestureReferenceSheet
            isOpen={isSheetOpen}
            onClose={() => setIsSheetOpen(false)}
            onSimulateGesture={onSendMessage}
            isEmbedded={true}
          />
        </React.Suspense>
      )}
    </div>
  );
});