package opencodego

import (
	"context"
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/enterpilot/gomodel/internal/core"
	"github.com/enterpilot/gomodel/internal/modeldata"
	"github.com/enterpilot/gomodel/internal/providers"
	"github.com/enterpilot/gomodel/internal/providers/providertest"
)

func modelsByID(resp *core.ModelsResponse) map[string]core.Model {
	byID := make(map[string]core.Model, len(resp.Data))
	for _, model := range resp.Data {
		byID[model.ID] = model
	}
	return byID
}

// ListModels must keep OpenCode Go's type, limits, modalities, capabilities,
// and pricing, and catalogue decision models as utility models with no
// generation mode so /v1/systemone and /v1/decisions can route them.
func TestListModels_ParsesModelMetadata(t *testing.T) {
	server, capture := providertest.JSONServer(t, http.StatusOK, `{"object":"list","data":[
		{"id":"jev-1.14","object":"model","created":1797577868,"owned_by":"opencode",
		 "name":"Jev 1.14","description":"System One model for fast, typed probabilistic decisions over text or structured state",
		 "family":"jev","type":"decision","modalities":{"input":["text","image/png","image/jpeg"],"output":["decision"]},
		 "capabilities":{"tools":{"supported":false},"reasoning":{"supported":false},"structured_output":true},
		 "limit":{"context":64000},
		 "cost":{"text":{"input":{"price":0.042},"output":{"price":0}}},
		 "api":{"systemone":{"base_url":"https://opencode.ai/inference/go/systemone/v1"}},
		 "recommended_api":"systemone"},
		{"id":"glm-5.3","object":"model","created":1797577868,"owned_by":"opencode",
		 "name":"GLM-5.3","description":"Flagship GLM model","family":"glm","type":"chat",
		 "modalities":{"input":["text","image/png","application/pdf"],"output":["text"]},
		 "capabilities":{"tools":{"supported":true},"reasoning":{"supported":true},"structured_output":true},
		 "limit":{"context":1000000,"output":131072},
		 "cost":{"text":{"input":{"price":1.4,"cache":{"read":0.26,"write":{"30m":1.75}}},"output":{"price":4.4}},"audio":{"input":{"price":2}}},
		 "api":{"chat-completions":{"base_url":"https://opencode.ai/inference/go/openai/v1"}}},
		{"id":"text-embedding-3-small","object":"model","created":1797577868,"owned_by":"opencode",
		 "name":"text-embedding-3-small","type":"embedding","modalities":{"input":["text"],"output":["embedding"]},
		 "limit":{"context":8192},
		 "cost":{"text":{"input":{"price":0.02},"output":{"price":0}}},
		 "api":{"embeddings":{"base_url":"https://opencode.ai/inference/go/openai/v1"}}},
		{"id":"plain-model","object":"model"}
	]}`)
	provider := newTestProvider(server.URL, server.Client())

	resp, err := provider.ListModels(context.Background())
	require.NoError(t, err)

	req := capture.Last(t)
	assert.Equal(t, "/models", req.Path)
	assert.Equal(t, "Bearer sk-opencode", req.Header.Get("Authorization"))

	require.Len(t, resp.Data, 4)
	byID := modelsByID(resp)

	jev := byID["jev-1.14"]
	require.NotNil(t, jev.Metadata)
	assert.Empty(t, jev.Metadata.Modes)
	assert.Equal(t, []core.ModelCategory{core.CategoryUtility}, jev.Metadata.Categories)
	assert.Equal(t, "Jev 1.14", jev.Metadata.DisplayName)
	assert.Equal(t, "System One model for fast, typed probabilistic decisions over text or structured state", jev.Metadata.Description)
	assert.Equal(t, "jev", jev.Metadata.Family)
	require.NotNil(t, jev.Metadata.ContextWindow)
	assert.Equal(t, 64000, *jev.Metadata.ContextWindow)
	assert.Nil(t, jev.Metadata.MaxOutputTokens)
	assert.Equal(t, map[string]bool{
		"structured_output": true,
		"vision":            true,
	}, jev.Metadata.Capabilities)
	require.NotNil(t, jev.Metadata.Pricing)
	assert.Equal(t, "USD", jev.Metadata.Pricing.Currency)
	require.NotNil(t, jev.Metadata.Pricing.InputPerMtok)
	assert.InDelta(t, 0.042, *jev.Metadata.Pricing.InputPerMtok, 1e-12)
	require.NotNil(t, jev.Metadata.Pricing.OutputPerMtok)
	assert.InDelta(t, 0, *jev.Metadata.Pricing.OutputPerMtok, 1e-12)
	assert.Nil(t, jev.Metadata.Pricing.CachedInputPerMtok)

	glm := byID["glm-5.3"]
	require.NotNil(t, glm.Metadata)
	assert.Equal(t, []string{"chat"}, glm.Metadata.Modes)
	assert.Equal(t, []core.ModelCategory{core.CategoryTextGeneration}, glm.Metadata.Categories)
	require.NotNil(t, glm.Metadata.ContextWindow)
	assert.Equal(t, 1000000, *glm.Metadata.ContextWindow)
	require.NotNil(t, glm.Metadata.MaxOutputTokens)
	assert.Equal(t, 131072, *glm.Metadata.MaxOutputTokens)
	assert.Equal(t, map[string]bool{
		"function_calling":  true,
		"reasoning":         true,
		"structured_output": true,
		"vision":            true,
		"pdf_input":         true,
	}, glm.Metadata.Capabilities)
	require.NotNil(t, glm.Metadata.Pricing)
	require.NotNil(t, glm.Metadata.Pricing.InputPerMtok)
	assert.InDelta(t, 1.4, *glm.Metadata.Pricing.InputPerMtok, 1e-12)
	require.NotNil(t, glm.Metadata.Pricing.OutputPerMtok)
	assert.InDelta(t, 4.4, *glm.Metadata.Pricing.OutputPerMtok, 1e-12)
	require.NotNil(t, glm.Metadata.Pricing.CachedInputPerMtok)
	assert.InDelta(t, 0.26, *glm.Metadata.Pricing.CachedInputPerMtok, 1e-12)
	assert.Nil(t, glm.Metadata.Pricing.CacheWritePerMtok, "a per-TTL cache write object has no single scalar rate")
	require.NotNil(t, glm.Metadata.Pricing.AudioInputPerMtok)
	assert.InDelta(t, 2, *glm.Metadata.Pricing.AudioInputPerMtok, 1e-12)

	embedding := byID["text-embedding-3-small"]
	require.NotNil(t, embedding.Metadata)
	assert.Equal(t, []string{"embedding"}, embedding.Metadata.Modes)
	assert.Equal(t, []core.ModelCategory{core.CategoryEmbedding}, embedding.Metadata.Categories)
	require.NotNil(t, embedding.Metadata.Pricing)
	require.NotNil(t, embedding.Metadata.Pricing.InputPerMtok)
	assert.InDelta(t, 0.02, *embedding.Metadata.Pricing.InputPerMtok, 1e-12)

	plain := byID["plain-model"]
	assert.Nil(t, plain.Metadata, "an entry with no descriptive metadata keeps the generic shape")
}

// The static catalog carries chat entries for jev-1.14, gemini-decision-1,
// and gpt-6-luna-decision from OpenCode Zen. OpenCode Go's discovery says
// those IDs (and gemini-decision-2) are decision models, so catalog enrichment
// must not reintroduce a chat mode that blocks /v1/systemone and /v1/decisions
// at the gateway entry.
func TestRegistryEnrichment_KeepsDecisionModelsFreeOfCatalogChatMode(t *testing.T) {
	server, _ := providertest.JSONServer(t, http.StatusOK, `{"object":"list","data":[
		{"id":"jev-1.14","object":"model","type":"decision",
		 "modalities":{"input":["text","image/png","image/jpeg"],"output":["decision"]},
		 "capabilities":{"structured_output":true},
		 "api":{"systemone":{"base_url":"https://opencode.ai/inference/go/systemone/v1"}}},
		{"id":"gemini-decision-1","object":"model","type":"decision",
		 "modalities":{"input":["text","image/png","audio/wav","video/mp4","application/pdf"],"output":["decision"]},
		 "capabilities":{"tools":{"supported":false},"reasoning":{"supported":false}},
		 "api":{"systemone":{"base_url":"https://opencode.ai/inference/go/systemone/v1","compatibility":{"media_input":"state"}}}},
		{"id":"gemini-decision-2","object":"model","type":"decision",
		 "modalities":{"input":["text","image/png"],"output":["decision"]},
		 "api":{"systemone":{"base_url":"https://opencode.ai/inference/go/systemone/v1","compatibility":{"media_input":"state"}}}},
		{"id":"gpt-6-luna-decision","object":"model","type":"decision",
		 "modalities":{"input":["text","image/png","image/jpeg"],"output":["decision"]},
		 "api":{"systemone":{"base_url":"https://opencode.ai/inference/go/systemone/v1","compatibility":{"media_input":"state"}}}}
	]}`)
	provider := newTestProvider(server.URL, server.Client())

	registry := providers.NewModelRegistry()
	registry.RegisterProviderWithNameAndType(provider, "opencode_go", "opencode_go")
	raw := []byte(`{
		"version": 1,
		"updated_at": "2026-12-01T00:00:00Z",
		"models": {
			"jev-1.14": {
				"display_name": "Jev 1.14",
				"modes": ["chat"],
				"pricing": {"currency": "USD", "input_per_mtok": 0.042, "output_per_mtok": 0}
			},
			"gemini-decision-1": {
				"display_name": "Gemini Decision 1",
				"modes": ["chat"],
				"pricing": {"currency": "USD", "input_per_mtok": 0.1}
			},
			"gpt-6-luna-decision": {
				"display_name": "GPT 6 Luna Decision",
				"modes": ["chat"],
				"pricing": {"currency": "USD", "input_per_mtok": 0.1}
			}
		}
	}`)
	list, err := modeldata.Parse(raw)
	require.NoError(t, err)
	registry.SetModelList(list, raw)
	require.NoError(t, registry.Initialize(t.Context()))

	for _, id := range []string{"jev-1.14", "gemini-decision-1", "gemini-decision-2", "gpt-6-luna-decision"} {
		t.Run(id, func(t *testing.T) {
			model, ok := registry.LookupModel("opencode_go/" + id)
			require.True(t, ok)
			require.NotNil(t, model.Metadata)
			assert.Empty(t, model.Metadata.Modes, "decision model must have no generation mode")
			assert.Equal(t, []core.ModelCategory{core.CategoryUtility}, model.Metadata.Categories)
			assert.True(t, model.Metadata.Capabilities["vision"])
		})
	}
}

func TestListModels_StampsScalarCacheWritePrice(t *testing.T) {
	server, _ := providertest.JSONServer(t, http.StatusOK, `{"data":[{"id":"kimi-k3","type":"chat",
		"cost":{"text":{"input":{"price":3,"cache":{"read":0.3,"write":3}},"output":{"price":15}}}}]}`)
	provider := newTestProvider(server.URL, server.Client())

	resp, err := provider.ListModels(context.Background())
	require.NoError(t, err)
	require.Len(t, resp.Data, 1)
	meta := resp.Data[0].Metadata
	require.NotNil(t, meta)
	require.NotNil(t, meta.Pricing)
	require.NotNil(t, meta.Pricing.CachedInputPerMtok)
	assert.InDelta(t, 0.3, *meta.Pricing.CachedInputPerMtok, 1e-12)
	require.NotNil(t, meta.Pricing.CacheWritePerMtok)
	assert.InDelta(t, 3, *meta.Pricing.CacheWritePerMtok, 1e-12)
}

func TestListModels_UpstreamErrorPropagates(t *testing.T) {
	server, _ := providertest.JSONServer(t, http.StatusUnauthorized, `{"error":{"message":"invalid api key"}}`)
	provider := newTestProvider(server.URL, server.Client())

	_, err := provider.ListModels(context.Background())
	require.Error(t, err)
	var gatewayErr *core.GatewayError
	require.ErrorAs(t, err, &gatewayErr)
	assert.Equal(t, http.StatusUnauthorized, gatewayErr.HTTPStatusCode())
}
