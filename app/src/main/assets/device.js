if (!Element.prototype.replaceChildren) {
  Element.prototype.replaceChildren = function (...children) {
    this.textContent = '';
    this.append(...children);
  };
}
if (!window.AbortController) {
  window.AbortController = class {
    constructor() {
      this.signal = document.createDocumentFragment();
      this.signal.aborted = false;
    }
    abort() {
      if (this.signal.aborted) return;
      this.signal.aborted = true;
      this.signal.dispatchEvent(new Event('abort'));
    }
  };
}
if (!Promise.prototype.finally) {
  Promise.prototype.finally = function (onFinally) {
    if (typeof onFinally !== 'function') return this.then(onFinally, onFinally);
    return this.then(value => Promise.resolve(onFinally()).then(() => value), reason => Promise.resolve(onFinally()).then(() => {
      throw reason;
    }));
  };
}
(() => {
  'use strict';

  const native = window.NikitaPlatform;
  const requests = new Map();
  let serial = 0;
  let speech = null;
  const recentTranslations = new Map();
  // Model and route of the latest translation, shown under it and saved in the journal.
  let lastVariant = '';
  function request(start, event, signal) {
    const id = ++serial;
    let abort;
    const promise = new Promise((resolve, reject) => {
      function finish(value, error) {
        if (!requests.delete(id)) return;
        if (signal) signal.removeEventListener('abort', abort);
        if (error) reject(error);else resolve(value);
      }
      abort = () => {
        if (!requests.has(id)) return;
        finish('', new DOMException('Операция остановлена.', 'AbortError'));
        native.cancel(id);
      };
      requests.set(id, ({
        type,
        value
      }) => {
        if (type === 'result') finish(value);else if (type === 'error') finish('', new Error(value));else if (event) event(type, value);
      });
      try {
        if (signal !== null && signal !== void 0 && signal.aborted) {
          abort();
          return;
        }
        signal === null || signal === void 0 || signal.addEventListener('abort', abort, {
          once: true
        });
        start(id);
      } catch (error) {
        finish('', error);
      }
    });
    return {
      id,
      promise,
      abort
    };
  }
  function voiceInput(BrowserInput) {
    return class AndroidVoiceInput extends BrowserInput {
      start() {
        if (this.phase !== 'idle') return;
        this.setPhase('requesting');
        this.onNotice('');
        const audioParts = [];
        const job = request(id => native.record(id, this.getLang()), (type, value) => {
          if (type === 'recording' && !value) {
            this.onAudio(null);
            if (this.phase !== 'finishing') this.setPhase('recording');
          } else if (type === 'recording-saved') {
            // The phrase was saved with the other recordings; the journal entry links to it.
            window.dispatchEvent(new CustomEvent('nikita-voice-recording', {
              detail: value
            }));
          } else if (type === 'lang') {
            // Whisper tiny heard which language the phrase is in; the page warns about a wrong direction.
            try {
              window.dispatchEvent(new CustomEvent('nikita-voice-lang', {
                detail: JSON.parse(value)
              }));
            } catch (_unused) {}
          } else if (type === 'finishing') {
            this.setPhase('finishing');
            this.onNotice('Обработка записи…');
          } else if (type === 'audio-part' || type === 'audio') {
            const binary = atob(value);
            const bytes = new Uint8Array(binary.length);
            for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
            audioParts.push(bytes);
            if (type === 'audio') {
              this.onAudio(new Blob(audioParts, {
                type: 'audio/wav'
              }), {
                transcribed: true
              });
              audioParts.length = 0;
            }
          }
        });
        this.session = job;
        job.promise.then(text => {
          if (this.session !== job) return;
          this.session = null;
          this.setPhase('idle');
          if (text) this.onText(text);
        }, error => {
          if (this.session !== job) return;
          this.session = null;
          this.setPhase('idle');
          this.onNotice(error.message);
        });
      }
      stop() {
        if (!this.session || this.phase === 'finishing') return;
        this.setPhase('finishing');
        native.finish(this.session.id);
      }
      cancel() {
        this.press = null;
        if (!this.session) return;
        this.session.abort();
        this.session = null;
        this.setPhase('idle');
      }
    };
  }
  window.NikitaDevice = Object.freeze({
    voiceInput,
    status() {
      return JSON.parse(native.status());
    },
    async translate(text, from, to, signal) {
      if (signal && signal.aborted) throw new DOMException('Операция остановлена.', 'AbortError');
      const key = JSON.stringify([from, to, text]);
      if (recentTranslations.has(key)) {
        const cached = recentTranslations.get(key);
        lastVariant = cached.variant;
        return cached.value;
      }
      let variant = '';
      const value = await request(id => native.translate(id, text, from, to), (type, label) => {
        if (type === 'variant') variant = label;
      }, signal).promise;
      lastVariant = variant;
      if (value && value.trim()) {
        if (recentTranslations.size >= 32) recentTranslations.delete(recentTranslations.keys().next().value);
        recentTranslations.set(key, { value, variant });
      }
      return value;
    },
    lastVariant() {
      return lastVariant;
    },
    // Several different translations; onResult gets {text, route, viaEnglish, note, index} as each is ready.
    translationVariants(text, from, to, onResult, signal) {
      if (typeof native.translateVariants !== 'function') return null;
      return request(id => native.translateVariants(id, text, from, to), (type, value) => {
        if (type !== 'variant-result') return;
        try {
          onResult(JSON.parse(value));
        } catch (_unused) {}
      }, signal).promise;
    },
    // The user kept another variant: the same text shows it again, and the journal entry gets it.
    chooseTranslation(text, from, to, translation, variant) {
      recentTranslations.set(JSON.stringify([from, to, text]), { value: translation, variant: variant || '' });
      lastVariant = variant || '';
      if (typeof native.journalChoose === 'function') native.journalChoose(JSON.stringify({ from, to, source: text, translation, variant: variant || '' }));
    },
    // Hears one phrase of a saved recording again; each different reading arrives with its translation.
    rehearPhrase(recording, fromMs, toMs, from, to, onResult, signal) {
      if (typeof native.rehear !== 'function') return null;
      return request(id => native.rehear(id, recording, fromMs, toMs, from, to), (type, value) => {
        if (type !== 'rehear-result') return;
        try {
          onResult(JSON.parse(value));
        } catch (_unused) {}
      }, signal).promise;
    },
    // The user kept another reading or translation of a recorded phrase: its journal entry gets it.
    replacePhrase(choice) {
      if (typeof native.journalReplacePhrase !== 'function') return false;
      recentTranslations.set(JSON.stringify([choice.from, choice.to, choice.source]), { value: choice.translation, variant: choice.variant || '' });
      return native.journalReplacePhrase(JSON.stringify(choice));
    },
    // The optional on-device AI editor. Each returns null when this Android build has no editor.
    // aiImprove: {from, to, text, alternatives?, context?, spoken?} -> {translation, english, variant}.
    aiImprove(job, onStep, signal) {
      if (typeof native.aiImprove !== 'function') return null;
      return request(id => native.aiImprove(id, JSON.stringify(job)), (type, value) => {
        if (type === 'ai-step' && onStep) onStep(value);
      }, signal).promise.then(value => JSON.parse(value));
    },
    // aiPick: {from, to, candidates: [{source, translation}], context?} -> {index}.
    aiPick(job, onStep, signal) {
      if (typeof native.aiPick !== 'function') return null;
      return request(id => native.aiPick(id, JSON.stringify(job)), (type, value) => {
        if (type === 'ai-step' && onStep) onStep(value);
      }, signal).promise.then(value => JSON.parse(value));
    },
    // Every phrase of a saved talk: onEvent('progress' | 'phrase', data). Resolves with {phrases}.
    aiRecording(recording, onEvent, signal) {
      if (typeof native.aiRecording !== 'function') return null;
      return request(id => native.aiRecording(id, recording), (type, value) => {
        try {
          if (type === 'ai-progress') onEvent('progress', JSON.parse(value));else if (type === 'ai-phrase') onEvent('phrase', JSON.parse(value));
        } catch (_unused) {}
      }, signal).promise.then(value => {
        recentTranslations.clear();
        return JSON.parse(value);
      });
    },
    // The same phrases through every downloaded translator: {from, to, phrases, models?}.
    // onEvent('step' | 'model', data); resolves with {route, fast, models}. Null in older Android builds.
    compareModels(job, onEvent, signal) {
      if (typeof native.compareModels !== 'function') return null;
      return request(id => native.compareModels(id, JSON.stringify(job)), (type, value) => {
        try {
          if (type === 'model-step') onEvent('step', JSON.parse(value));else if (type === 'model-result') onEvent('model', JSON.parse(value));
        } catch (_unused) {}
      }, signal).promise.then(value => JSON.parse(value));
    },
    // Comparing models, routes and voices (test build). Absent in older Android builds.
    variants() {
      if (typeof native.variants !== 'function') return null;
      try {
        return JSON.parse(native.variants());
      } catch (_unused) {
        return null;
      }
    },
    setVariants(settings) {
      if (typeof native.setVariants === 'function') native.setVariants(JSON.stringify(settings));
      recentTranslations.clear();
    },
    downloadAction(action, packId) {
      if (typeof native.downloadAction === 'function') native.downloadAction(action, packId || '');
    },
    compare(text, from, to, onResult, signal) {
      return request(id => native.compare(id, text, from, to), (type, value) => {
        if (type !== 'variant-result') return;
        try {
          onResult(JSON.parse(value));
        } catch (_unused) {}
      }, signal).promise;
    },
    prepare(from, to, voiceId) {
      if (typeof native.prepare === 'function') native.prepare(from, to, voiceId || '');
    },
    hasShonaNumberGroups(text) {
      return typeof native.hasShonaNumberGroups === 'function' && native.hasShonaNumberGroups(text);
    },
    speak(text, lang, voiceId) {
      const job = request(id => {
        if (voiceId && typeof native.speakWithVoice === 'function') {
          native.speakWithVoice(id, text, lang, voiceId);
        } else native.speak(id, text, lang);
      });
      speech = job;
      return job.promise.finally(() => {
        if (speech === job) speech = null;
      });
    },
    stopSpeech() {
      if (speech) speech.abort();
      speech = null;
    },
    live(from, to, onEvent) {
      const job = request(id => native.live(id, from, to), (type, value) => onEvent(type, value));
      return {
        promise: job.promise,
        stop: () => native.finish(job.id),
        abort: job.abort
      };
    },
    journal: Object.freeze({
      add(from, to, source, translation, mode, variant, recording) {
        if (recording && typeof native.journalAddEntry === 'function') native.journalAddEntry(JSON.stringify({
          from, to, source, translation, mode, variant: variant || '', recording
        }));
        else if (variant && typeof native.journalAddVariant === 'function') native.journalAddVariant(from, to, source, translation, mode, variant);
        else if (typeof native.journalAdd === 'function') native.journalAdd(from, to, source, translation, mode);
      },
      read() {
        if (typeof native.journalRead !== 'function') return [];
        try {
          return JSON.parse(native.journalRead());
        } catch (_unused) {
          return [];
        }
      },
      clear() {
        if (typeof native.journalClear === 'function') native.journalClear();
      },
      exportFile() {
        return typeof native.journalExport === 'function' ? native.journalExport() : 'Сохранение журнала недоступно.';
      }
    }),
    // Saved voice recordings (talks and voice phrases).
    recordings: Object.freeze({
      available: typeof native.recordingsList === 'function',
      list() {
        if (typeof native.recordingsList !== 'function') return { items: [], bytes: 0 };
        try {
          return JSON.parse(native.recordingsList());
        } catch (_unused) {
          return { items: [], bytes: 0 };
        }
      },
      play(id, key, fromMs, toMs) {
        if (typeof native.recordingPlay === 'function') native.recordingPlay(id, key, fromMs || 0, toMs || 0);
      },
      stop() {
        if (typeof native.recordingStop === 'function') native.recordingStop();
      },
      pause() {
        if (typeof native.recordingPause === 'function') native.recordingPause();
      },
      resume() {
        if (typeof native.recordingResume === 'function') native.recordingResume();
      },
      // Jump to ms; starts the recording paused there if another one is loaded.
      seek(id, ms) {
        if (typeof native.recordingSeek === 'function') native.recordingSeek(id, Math.max(0, ms || 0));
      },
      share(id, text) {
        if (typeof native.recordingShare === 'function') native.recordingShare(id, text || '');
      },
      download(id, text) {
        return typeof native.recordingDownload === 'function' ? native.recordingDownload(id, text || '') : 'Сохранение недоступно.';
      },
      remove(id) {
        if (typeof native.recordingDelete === 'function') native.recordingDelete(id);
      },
      removeAll() {
        if (typeof native.recordingDeleteAll === 'function') native.recordingDeleteAll();
      },
      importFile(from, to) {
        if (typeof native.importAudio === 'function') native.importAudio(from || 'sn', to || 'ru');
      }
    }),
    // Translate a saved talk again from its audio; onEvent gets 're-progress' and 're-phrase'.
    // With from ('ru' or 'sn') the talk gets that direction first: it was recorded with the wrong one.
    retranslate(recording, onEvent, signal, from) {
      if (typeof native.retranslate !== 'function') return null;
      const start = from && typeof native.retranslateFrom === 'function' ? id => native.retranslateFrom(id, recording, from) : id => native.retranslate(id, recording);
      return request(start, (type, value) => {
        try {
          onEvent(type, JSON.parse(value));
        } catch (_unused) {}
      }, signal).promise;
    },
    // Recognize a saved voice phrase again in lang ('ru' or 'sn'); resolves with the text.
    retranscribe(recording, lang, signal) {
      if (typeof native.retranscribe !== 'function') return null;
      return request(id => native.retranscribe(id, recording, lang), null, signal).promise;
    },
    // Forget translations kept in memory for repeated requests; part of clearing history.
    forgetTranslations() {
      recentTranslations.clear();
      lastVariant = '';
    },
    setLiveDrafts(enabled) {
      if (typeof native.setLiveDrafts === 'function') native.setLiveDrafts(!!enabled);
    },
    setFastTranslation(enabled) {
      if (typeof native.setFastTranslation === 'function') native.setFastTranslation(!!enabled);
      recentTranslations.clear();
    },
    receive(event) {
      if (event.type === 'downloads') {
        try {
          window.dispatchEvent(new CustomEvent('nikita-variants', {
            detail: JSON.parse(event.value)
          }));
        } catch (_unused) {}
        return;
      }
      const global = {
        playback: 'nikita-playback',
        'recordings-changed': 'nikita-recordings',
        'recordings-message': 'nikita-recordings-message',
        'recording-imported': 'nikita-recording-imported'
      }[event.type];
      if (global && !event.id) {
        let detail = event.value;
        if (event.type === 'playback') {
          try {
            detail = JSON.parse(event.value);
          } catch (_unused) {
            return;
          }
        }
        window.dispatchEvent(new CustomEvent(global, {
          detail
        }));
        return;
      }
      if (event.type === 'timing') {
        try {
          window.dispatchEvent(new CustomEvent('nikita-timing', {
            detail: JSON.parse(event.value)
          }));
        } catch (_unused) {}
        return;
      }
      const listener = requests.get(event.id);
      if (listener) listener(event);
    }
  });
})();
