"""Repeatable live-model check. Outputs evidence, not a human-likeness score."""
import asyncio
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding='utf-8')
from app.llm.adapter import build_adapter
from app.pipeline import CompanionPipeline
from app.storage.database import Database

CASES = [
    ('context', 'text', [
        'I rehearsed for days but my mind went blank during the project demo.',
        'They were all staring and I forgot even the introduction.',
        'I felt so embarrassed I just wanted to leave the room.',
        'Please explain in detail how I could prepare differently next time, including what to do if I freeze again.',
        'Thanks. No more questions please.',
    ]),
    ('listening', 'voice', ['I miss my dad tonight. No advice please, just listen.']),
    ('banter and repair', 'voice', ['Roast me gently for spending two hours choosing a movie.', 'Actually that hurt.']),
    ('voice depth', 'voice_reply', ['Explain in detail how to prepare for a presentation when I get anxious. Give me a practical plan.']),
    ('greeting', 'text', ['hii']),
]


async def main():
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        pipe = CompanionPipeline(Database(Path(tmp) / 'eval.db'), build_adapter())
        pipe.text_emotion.load()
        for name, mode, turns in CASES:
            cid = None
            for message in turns:
                row = {'case': name, 'model': pipe.llm.model, 'mode': mode, 'input': message}
                async for event in pipe.run_turn('quality-eval', cid, message, mode=mode):
                    data = event['data']
                    if event['event'] == 'meta':
                        cid = data['conversation_id']
                    elif event['event'] == 'analysis':
                        row['policy'] = data['orchestration']['structured_context']['dialogue']
                    elif event['event'] == 'done':
                        row.update(reply=data['text'], latency=data['latency'], words=len(data['text'].split()), questions=data['text'].count('?'))
                    elif event['event'] == 'error':
                        row['error'] = data
                results.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
        await pipe.llm._client.aclose()
        pipe.db._conn.close()
    model_slug = pipe.llm.model.replace(':', '-')
    destination = Path(__file__).resolve().parents[1] / 'evaluation' / f'companion-{model_slug}.json'
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')


asyncio.run(main())
