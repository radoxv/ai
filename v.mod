Module {
	name: 'ai'
	description: 'Explicit-policy V AI library: verified model manifests and local registry, Unicode-aware tokenization and streaming detokenization, local tensor inference, streaming generation and sampling, bounded schema-constrained structured output, tenant-isolated paged KV cache, continuous-batching serving scheduler with SLO quantiles, pre-filter-authorized hybrid retrieval, leakage-checked evaluation with Riskweir neutral JSONL export, out-of-model data/control separation guardrails, schema-validated typed tool calling, journaled replayable runs, declarative skill catalog, bounded agent orchestration, bounded multimodal preprocessing, reference/adapter training, privacy-first edge routing, static-arena TinyML, and offline embodied/VLA/world-model evaluation adapters'
	version: '0.1.2'
	license: 'MIT'
	author: 'Lukasz Radkiewicz'
	repo_url: 'https://github.com/radoxv/ai'
	repo_branch: 'main'
	dependencies: [
		'https://github.com/radoxv/base',
		'https://github.com/radoxv/memory',
		'https://github.com/radoxv/kernels',
		'https://github.com/radoxv/codec',
		'https://github.com/radoxv/collections',
		'https://github.com/radoxv/storage',
		'https://github.com/radoxv/state',
		'https://github.com/radoxv/inspect',
		'https://github.com/radoxv/observe',
		'https://github.com/radoxv/search',
		'https://github.com/radoxv/security',
		'https://github.com/radoxv/app',
		'https://github.com/radoxv/tensor',
		'https://github.com/radoxv/compute',
		'https://github.com/radoxv/embedded',
		'https://github.com/radoxv/linalg',
	]
}
