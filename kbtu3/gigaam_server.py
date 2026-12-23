# Small speech-to-text server for the KBTU robot page, runs on your own computer:
#   Kazakh and Russian -> GigaAM Multilingual (open model from Sber)
#   English            -> Whisper (open model from OpenAI), loaded the first time you speak English
# Run it on your computer, then choose "GigaAM (this computer)" on the page.
#
# Kazakh + Russian (default): GigaAM Multilingual from Hugging Face, loaded like in our kazakh-profanity project
#   use the same Python environment as kazakh-profanity (it already has torch, transformers, hydra-core, omegaconf)
#   python3 gigaam_server.py                     (first start downloads the model)
#   python3 gigaam_server.py --size large_ctc    (bigger model, fewer mistakes, slower)
#
# Russian only: the gigaam package
#   pip install gigaam
#   python3 gigaam_server.py --model v3_e2e_rnnt
import argparse, json, os, tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='multilingual', help='multilingual (Kazakh + Russian) or a Russian gigaam model: v3_e2e_rnnt, v3_ctc, v2_rnnt')
ap.add_argument('--size', default='ctc', help='for multilingual: ctc (220M) or large_ctc (600M)')
ap.add_argument('--port', type=int, default=8765)
ap.add_argument('--whisper', default='openai/whisper-small.en', help='English model: openai/whisper-base.en (small, fast) or openai/whisper-small.en (better)')
ap.add_argument('--mock', action='store_true', help='no model, always answer one test sentence (to check the page)')
args = ap.parse_args()

if args.mock:
    transcribe = lambda path: 'первый робот иди в триста восемьдесят восемь'
elif args.model == 'multilingual':
    # the same way as in our kazakh-profanity project (kzprof/video.py)
    import torch
    from transformers import AutoModel
    from transformers import dynamic_module_utils as dmu
    original = dmu.get_imports
    # GigaAM imports pyannote only for long audio, which we do not use, so the import check skips it
    dmu.get_imports = lambda filename: [imp for imp in original(filename) if not imp.startswith('pyannote')]
    print('loading GigaAM Multilingual', args.size, '...')
    try:
        model = AutoModel.from_pretrained('ai-sage/GigaAM-Multilingual', revision=args.size, trust_remote_code=True)
    finally:
        dmu.get_imports = original
    model.to('cuda' if torch.cuda.is_available() else 'cpu').eval()   # MPS is flaky for GigaAM, CPU is fast enough
    def transcribe(path):
        res = model.transcribe(path)
        if hasattr(res, 'text'): return res.text
        if isinstance(res, dict): return res.get('text', '')
        return str(res)
else:
    import gigaam
    print('loading GigaAM model', args.model, '...')
    model = gigaam.load_model(args.model)
    def transcribe(path):
        res = model.transcribe(path)
        if hasattr(res, 'text'): return res.text            # newer versions return an object
        if isinstance(res, dict): return res.get('text', '')
        return str(res)

# ---------- English: Whisper (plain, no prompt: a prompt made it write nonsense in new transformers versions)
whisper = None
def transcribe_en(path):
    global whisper
    if args.mock: return 'robot one go to three eight eight'
    import soundfile as sf, torch
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    if whisper is None:
        print('loading', args.whisper, '...')
        whisper = (WhisperProcessor.from_pretrained(args.whisper), WhisperForConditionalGeneration.from_pretrained(args.whisper).eval())
    proc, model = whisper
    audio, sr = sf.read(path, dtype='float32')
    if audio.ndim > 1: audio = audio.mean(axis=1)
    peak = float(abs(audio).max()) if len(audio) else 0.0
    if peak < 1e-3: return ''                                   # silence
    audio = audio / peak * 0.9                                  # same loudness every time
    if sr != 16000:                                             # Whisper needs 16 kHz
        import numpy as np
        n = int(len(audio) * 16000 / sr); audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype('float32'); sr = 16000
    feats = proc(audio, sampling_rate=sr, return_tensors='pt').input_features
    with torch.no_grad():
        ids = model.generate(feats, max_new_tokens=40, num_beams=1)
    text = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
    if len(text.split()) > 20: text = ''                        # a long text = the model made it up
    print('English heard:', text)
    return text

class Handler(BaseHTTPRequestHandler):
    def cors(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.send_header('Access-Control-Allow-Private-Network', 'true')   # lets the GitHub page talk to this computer
    def answer(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.cors()
        self.send_header('Content-Type', 'application/json; charset=utf-8'); self.send_header('Content-Length', str(len(body)))
        self.end_headers(); self.wfile.write(body)
    def do_OPTIONS(self):
        self.send_response(204); self.cors(); self.end_headers()
    def do_GET(self):
        if self.path.startswith('/health'): self.answer(200, {'ok': True, 'model': 'mock' if args.mock else (f'GigaAM Multilingual {args.size}' if args.model == 'multilingual' else args.model) + ' + ' + args.whisper.split('/')[-1]})
        else: self.answer(404, {'error': 'not found'})
    def do_POST(self):
        if not self.path.startswith('/transcribe'): return self.answer(404, {'error': 'not found'})
        data = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f: f.write(data); path = f.name
        try:
            lang = 'en' if 'lang=en' in self.path else 'kk'
            text = transcribe_en(path) if lang == 'en' else transcribe(path)
            print(f'heard ({lang}):', text); self.answer(200, {'text': text})
        except Exception as e:
            print('error:', e); self.answer(500, {'error': str(e)})
        finally:
            os.remove(path)

print(f'GigaAM server is ready: http://127.0.0.1:{args.port}  (press Ctrl+C to stop)')
ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
