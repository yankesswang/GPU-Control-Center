/** Browsing categories inferred from original names; never runtime capabilities. */
export const MODEL_CATEGORIES = ['llm','embedding','reranker','vlm','audio','auxiliary','other'] as const;
export type ModelCategory = typeof MODEL_CATEGORIES[number];

export function inferModelCategory(name:string, reportedType?:string):ModelCategory {
  const normalized=name.toLowerCase().replaceAll('\\','/');
  const type=(reportedType || '').toLowerCase();
  // Rerankers often share family names (BGE, MiniLM) with embedding models.
  if (/re[-_. ]?rank|cross[-_. ]?encoder/.test(normalized) || ['reranker','rerank','ranking'].includes(type)) return 'reranker';
  if (/embed|(?:^|[\/_.\s-])(?:bge|e5|gte|all-minilm|paraphrase-minilm|mxbai)(?:[\/_.\s:-]|$)/.test(normalized)
      || ['embedding','embeddings'].includes(type)) return 'embedding';
  if (['tts','stt','audio','asr'].includes(type) || /(?:^|[\/_.\s-])(?:tts|stt|asr|whisper)(?:[\/_.\s:-]|$)/.test(normalized)) return 'audio';
  if (['vlm','vision'].includes(type)) return 'vlm';
  if (/(?:^|[\/_.\s-])(?:mmproj|tokenizer)(?:[\/_.\s:-]|$)/.test(normalized)) return 'auxiliary';
  if (type && !['llm','chat','text','language','unknown'].includes(type)) return 'other';
  return 'llm';
}

export function modelCategoryLabel(category:ModelCategory):string {
  return {llm:'LLM',embedding:'Embedding',reranker:'Reranker',vlm:'VLM',audio:'Audio',auxiliary:'Auxiliary',other:'Other'}[category];
}
