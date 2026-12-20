import { LanguageModelV2StreamPart } from '@ai-sdk/provider';
import { HeliconeProvider } from '../helicone-provider';

const encoder = new TextEncoder();
const text = (content: string) =>
  'data: ' + JSON.stringify({ id: 's', choices: [{ delta: { content } }] });

async function collect(chunks: Uint8Array[]) {
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(chunk);
      controller.close();
    }
  });
  const fetchMock = jest.spyOn(globalThis, 'fetch').mockResolvedValueOnce(new Response(body));
  try {
    const model = new HeliconeProvider({ apiKey: 'unused' }).languageModel('gpt-4o-mini');
    const { stream } = await model.doStream({
      prompt: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }]
    });
    const parts: LanguageModelV2StreamPart[] = [];
    const reader = stream.getReader();
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) return parts;
        parts.push(value);
      }
    } finally {
      reader.releaseLock();
    }
  } finally {
    fetchMock.mockRestore();
  }
}

describe('doStream transport boundaries', () => {
  it('keeps both deltas when one read ends inside a UTF-8 character', async () => {
    const bytes = encoder.encode(text('Olá ') + '\n\n' + text('ação') + '\n\ndata: [DONE]\n\n');
    const cut = bytes.indexOf(0xa7); // second byte of ç
    expect(cut).toBeGreaterThan(0);
    const parts = await collect([bytes.slice(0, cut), bytes.slice(cut)]);
    expect(parts.filter(p => p.type === 'text-delta')).toEqual([
      { type: 'text-delta', id: 's', delta: 'Olá ' },
      { type: 'text-delta', id: 's', delta: 'ação' }
    ]);
  });

  it('handles single-byte reads across CRLF and a usage-only chunk', async () => {
    const bytes = encoder.encode([
      text('hi'),
      'data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}',
      'data: [DONE]', ''
    ].join('\r\n\r\n'));
    const parts = await collect(Array.from(bytes, byte => Uint8Array.of(byte)));
    expect(parts.map(p => p.type)).toEqual(['text-start', 'text-delta', 'finish']);
    expect(parts[2]).toMatchObject({
      usage: { inputTokens: 2, outputTokens: 1, totalTokens: 3 }
    });
  });

  it('preserves a complete final JSON line without a newline and skips malformed lines', async () => {
    const bytes = encoder.encode('data: {bad}\n\n' + text('last'));
    const parts = await collect([bytes.slice(0, -2), bytes.slice(-2)]);
    expect(parts.filter(p => p.type === 'text-delta')).toEqual([
      { type: 'text-delta', id: 's', delta: 'last' }
    ]);
    expect(parts.filter(p => p.type === 'finish')).toHaveLength(1);
  });
});
