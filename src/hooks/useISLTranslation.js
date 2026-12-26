import { useState, useEffect, useRef, useCallback } from 'react';
import { ISL_CONVERSATIONS, HUMAN_INPUT_POOL, ROBOT_INPUT_POOL } from '../data/islConversations';

// ─── Flask API Configuration ────────────────────────────────────────────────
const API_BASE = '/api';  // Proxied by Vite to http://localhost:5000

/**
 * Custom React Hook for managing live ISL translation feeds and Chat UI history.
 *
 * Supports two modes:
 *   1. LIVE mode  — sends MediaPipe landmarks to Flask API for real ML translation
 *   2. DEMO mode  — uses simulated typewriter text pools for UI demonstration
 */
export function useISLTranslation() {
  const [humanText, setHumanText] = useState('');
  const [robotText, setRobotText] = useState('');

  const [humanStreamText, setHumanStreamText] = useState('');
  const [robotStreamText, setRobotStreamText] = useState('');

  const [activeSide, setActiveSide] = useState(null); // 'human' | 'robot' | null
  const [isStreamingHuman, setIsStreamingHuman] = useState(false);
  const [isStreamingRobot, setIsStreamingRobot] = useState(false);

  const [messages, setMessages] = useState([]);

  const [isAutoDemo, setIsAutoDemo] = useState(false);

  const scenarioIdxRef = useRef(0);
  const exchangeIdxRef = useRef(0);
  const timerRef = useRef(null);
  const activeStreamRef = useRef(null);
  const requestSeqRef = useRef(0);
  const isMountedRef = useRef(true);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      requestSeqRef.current += 1;
      activeStreamRef.current = null;
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, []);

  // ─── Core Message System ────────────────────────────────────────────────
  const addMessage = useCallback((sender, text) => {
    if (!text || text.includes('Arduino not connected')) return;
    const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    setMessages(prev => [
      ...prev,
      {
        id: Date.now() + Math.random(),
        sender,
        text,
        timestamp: timeStr
      }
    ]);
  }, []);

  /**
   * Typewriter stream effect
   */
  const streamText = useCallback((targetSide, rawFullText, onDone) => {
    const fullText = (rawFullText != null) ? String(rawFullText) : '';
    if (fullText.includes('Arduino not connected')) {
      if (onDone) onDone();
      return;
    }
    let charIdx = 0;
    if (timerRef.current) clearInterval(timerRef.current);
    setIsStreamingHuman(false);
    setIsStreamingRobot(false);

    const isHuman = targetSide === 'human';
    const setFull = isHuman ? setHumanText : setRobotText;
    const setStream = isHuman ? setHumanStreamText : setRobotStreamText;
    const setStreaming = isHuman ? setIsStreamingHuman : setIsStreamingRobot;

    activeStreamRef.current = { side: targetSide, text: fullText };
    setActiveSide(targetSide);
    setStreaming(true);
    setFull(fullText);
    setStream('');

    timerRef.current = setInterval(() => {
      charIdx += 1;
      setStream(fullText.slice(0, charIdx));
      if (charIdx >= fullText.length) {
        clearInterval(timerRef.current);
        timerRef.current = null;
        activeStreamRef.current = null;
        setStreaming(false);
        addMessage(targetSide, fullText);
        if (onDone) onDone();
      }
    }, isHuman ? 45 : 55);
  }, [addMessage]);


  const postJson = useCallback(async (endpoint, payload) => {
    try {
      const res = await fetch(`${API_BASE}${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      return res.ok ? await res.json() : null;
    } catch (e) {
      console.warn(`API ${endpoint} error:`, e);
      return null;
    }
  }, []);

  const simplifyAndSign = useCallback(async (spokenText) => {
    const trimmed = spokenText?.trim();
    if (!trimmed) return;
    const simplified = await postJson('/llm/simplify', { text: trimmed });
    const rawKeywords = simplified?.robot_keywords || trimmed;
    const textToSign = rawKeywords.toUpperCase().replace(/_/g, ' ').replace(/[^A-Z0-9 ]/g, ' ').replace(/\s+/g, ' ').trim();
    if (textToSign) await postJson('/robot/sign', { text: textToSign });
  }, [postJson]);

  // ─── LLM API: Answer Specific User Question ─────────────────────────────
  const fetchAIAnswer = useCallback(async (userText) => {
    if (!userText || !userText.trim()) return null;
    const cleanQuery = userText.trim();
    const data = await postJson('/llm/answer', { text: cleanQuery });
    if (data?.answer) return data.answer;

    // Client-side smart fallback with word boundaries if API endpoint is unreachable
    const q = cleanQuery.toLowerCase();
    const hasWord = (regex) => regex.test(q);

    if (q.length <= 2 && !['hi', 'no', 'ok'].includes(q)) {
      return "Could you sign that again?";
    } else if (hasWord(/\b(washroom|toilet|restroom|bathroom)\b/)) {
      return "Down the hall on your left.";
    } else if (hasWord(/\b(water|drink|thirsty)\b/)) {
      return "Sure thing! Here's some water for you.";
    } else if (hasWord(/\b(food|hungry|eat)\b/)) {
      return "Let's grab a bite! What are you craving?";
    } else if (hasWord(/\b(hello|namaste|hi|hey)\b/)) {
      return "Hey! How's your day going?";
    } else if (hasWord(/\b(how are you|how do you do|how r u)\b/)) {
      return "Doing great, thanks! How about you?";
    } else if (hasWord(/\b(name|who are you)\b/)) {
      return "I'm SignBridge! Nice to meet you.";
    } else if (hasWord(/\b(thank|thanks)\b/)) {
      return "Anytime! Happy to help.";
    } else if (hasWord(/\b(help|assist)\b/)) {
      return "I'm right here! How can I help?";
    } else if (hasWord(/\b(bye|goodbye)\b/)) {
      return "Take care! See you soon.";
    } else if (q.includes('nice to meet you')) {
      return "Nice to meet you too!";
    }
    return "Got it! How can I help with that?";
  }, [postJson]);


  // ─── DEMO MODE: Simulated Conversation ──────────────────────────────────
  const triggerNextHuman = useCallback(() => {
    const seq = ++requestSeqRef.current;
    setIsAutoDemo(false);
    const text = HUMAN_INPUT_POOL[Math.floor(Math.random() * HUMAN_INPUT_POOL.length)];
    const cleanText = text.replace(/[\u{1F600}-\u{1F64F}\u{1F300}-\u{1F5FF}\u{1F680}-\u{1F6FF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}]/gu, '').trim();

    streamText('human', text, async () => {
      const aiAnswer = await fetchAIAnswer(cleanText);
      if (!isMountedRef.current || seq !== requestSeqRef.current) return;
      streamText('robot', aiAnswer);
    });
  }, [streamText, fetchAIAnswer]);

  const triggerNextRobot = useCallback(() => {
    requestSeqRef.current += 1;
    setIsAutoDemo(false);
    const text = ROBOT_INPUT_POOL[Math.floor(Math.random() * ROBOT_INPUT_POOL.length)];
    streamText('robot', text);
  }, [streamText]);

  const sendMessage = useCallback((customText, sender = 'human') => {
    if (!customText || !customText.trim()) return;
    const cleanText = customText.trim();
    const seq = ++requestSeqRef.current;
    setIsAutoDemo(false);
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (activeStreamRef.current) {
      const pending = activeStreamRef.current;
      activeStreamRef.current = null;
      addMessage(pending.side, pending.text);
    }

    if (sender === 'robot') {
      addMessage('robot', cleanText);
      setRobotText(cleanText);
      setRobotStreamText('');
      setIsStreamingHuman(false);
      setIsStreamingRobot(false);
      simplifyAndSign(cleanText);
      return;
    }

    // Path 1: Deaf user signed input -> AI response -> robot fingerspelling
    addMessage('human', cleanText);
    setHumanText(cleanText);
    setHumanStreamText('');
    setIsStreamingHuman(false);
    setIsStreamingRobot(false);

    (async () => {
      const aiAnswer = (await fetchAIAnswer(cleanText)) || "Got it! How can I help with that?";
      if (!isMountedRef.current || seq !== requestSeqRef.current) return;
      streamText('robot', aiAnswer);
      await simplifyAndSign(aiAnswer);
    })();
  }, [addMessage, fetchAIAnswer, streamText, simplifyAndSign]);


  const clearAll = useCallback(() => {
    requestSeqRef.current += 1;
    setIsAutoDemo(false);
    activeStreamRef.current = null;
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    setHumanText('');
    setRobotText('');
    setHumanStreamText('');
    setRobotStreamText('');
    setActiveSide(null);
    setIsStreamingHuman(false);
    setIsStreamingRobot(false);
    setMessages([]);
    fetch(`${API_BASE}/history/clear`, { method: 'POST' }).catch(() => {});
  }, []);

  const [demoStep, setDemoStep] = useState(0);
  const autoDemoTimeoutRef = useRef(null);

  // Auto conversation loop (demo mode only) - uses demoStep state to reliably progress
  useEffect(() => {
    if (!isAutoDemo) {
      if (autoDemoTimeoutRef.current) clearTimeout(autoDemoTimeoutRef.current);
      return;
    }

    const currentScenario = ISL_CONVERSATIONS[scenarioIdxRef.current];
    const exchanges = currentScenario.exchanges;
    const currentExchange = exchanges[exchangeIdxRef.current];

    if (!currentExchange) {
      scenarioIdxRef.current = (scenarioIdxRef.current + 1) % ISL_CONVERSATIONS.length;
      exchangeIdxRef.current = 0;
      setDemoStep(prev => prev + 1);
      return;
    }

    streamText(currentExchange.speaker, currentExchange.text, () => {
      autoDemoTimeoutRef.current = setTimeout(() => {
        exchangeIdxRef.current += 1;
        if (exchangeIdxRef.current >= exchanges.length) {
          scenarioIdxRef.current = (scenarioIdxRef.current + 1) % ISL_CONVERSATIONS.length;
          exchangeIdxRef.current = 0;
        }
        setDemoStep(prev => prev + 1);
      }, 1500);
    });

    return () => {
      if (autoDemoTimeoutRef.current) clearTimeout(autoDemoTimeoutRef.current);
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [isAutoDemo, demoStep, streamText]);

  return {
    // Existing display state
    humanText,
    robotText,
    humanStreamText,
    robotStreamText,
    activeSide,
    isStreamingHuman,
    isStreamingRobot,
    messages,
    sendMessage,
    isAutoDemo,
    setIsAutoDemo,
    triggerNextHuman,
    triggerNextRobot,
    clearAll,
  };
}
