import assert from 'node:assert/strict';
import {test} from 'node:test';
import {inferModelCategory,modelCategoryLabel} from '../src/modelCategory.ts';

test('reranker names take priority over shared embedding family names and runtime type',()=>{
  for (const name of ['BAAI/bge-reranker-v2-m3','Qwen.Qwen3-Reranker-4B.Q4_K_S.gguf','cross-encoder/ms-marco-MiniLM-L-6-v2','jina-reranker-v2-base-multilingual']) {
    assert.equal(inferModelCategory(name,'embedding'),'reranker',name);
  }
});
test('embedding names include common families, quantized files and Windows paths',()=>{
  for (const name of ['Qwen3-Embedding-0.6B-Q8_0.gguf','nomic-embed-text-v1.5','all-MiniLM-L6-v2-Q8_0.gguf','gpustack/bge-m3-Q8_0.gguf','multilingual-e5-large','Alibaba/gte-large','gpustack\\bge-m3-Q8_0.gguf']) {
    assert.equal(inferModelCategory(name,'llm'),'embedding',name);
  }
});
test('general LLMs remain distinct from audio and auxiliary files',()=>{
  for (const name of ['qwen3.8-27b','Qwen3.5-4B-Q4_K_S.gguf','llama3.2:latest','openai/gpt-oss-20b']) assert.equal(inferModelCategory(name),'llm',name);
  assert.equal(inferModelCategory('Qwen3-TTS-Tokenizer-0.6B'),'audio');
  assert.equal(inferModelCategory('mmproj-F16.gguf'),'auxiliary');
  assert.equal(inferModelCategory('sample','vision'),'vlm');
  assert.equal(inferModelCategory('sample','embedding'),'embedding');
  assert.equal(inferModelCategory('sample','reranker'),'reranker');
  assert.equal(inferModelCategory('model','checkpoint'),'other');
  assert.equal(modelCategoryLabel('reranker'),'Reranker');
});
