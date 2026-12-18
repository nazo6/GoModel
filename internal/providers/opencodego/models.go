package opencodego

import (
	"bytes"
	"context"
	"math"
	"net/http"
	"strings"

	"github.com/goccy/go-json"

	"github.com/enterpilot/gomodel/internal/core"
	"github.com/enterpilot/gomodel/internal/llmclient"
	"github.com/enterpilot/gomodel/internal/providers"
)

// openCodeGoModel is the subset of OpenCode Go's /models entry the gateway
// reads beyond the OpenAI-compatible shape: the model type (chat, decision,
// embedding), modalities, capabilities, limits, and per-million-token cost.
type openCodeGoModel struct {
	ID          string `json:"id"`
	Object      string `json:"object"`
	Created     int64  `json:"created"`
	OwnedBy     string `json:"owned_by"`
	Name        string `json:"name"`
	Description string `json:"description"`
	Family      string `json:"family"`
	Type        string `json:"type"`
	Modalities  struct {
		Input  []string `json:"input"`
		Output []string `json:"output"`
	} `json:"modalities"`
	Capabilities struct {
		Tools struct {
			Supported bool `json:"supported"`
		} `json:"tools"`
		Reasoning struct {
			Supported bool `json:"supported"`
		} `json:"reasoning"`
		StructuredOutput bool `json:"structured_output"`
	} `json:"capabilities"`
	Limit struct {
		Context int `json:"context"`
		Output  int `json:"output"`
	} `json:"limit"`
	Cost openCodeGoCost             `json:"cost"`
	API  map[string]json.RawMessage `json:"api"`
}

type openCodeGoCost struct {
	Text struct {
		Input struct {
			Price *float64 `json:"price"`
			Cache struct {
				Read  json.RawMessage `json:"read"`
				Write json.RawMessage `json:"write"`
			} `json:"cache"`
		} `json:"input"`
		Output struct {
			Price *float64 `json:"price"`
		} `json:"output"`
	} `json:"text"`
	Audio struct {
		Input struct {
			Price *float64 `json:"price"`
		} `json:"input"`
	} `json:"audio"`
}

// ListModels parses OpenCode Go's native models listing so decision models
// and their metadata survive into the gateway catalog. OpenCode Go tags
// decision models (Jev) with type "decision" and api.systemone instead of a
// generation mode; cataloguing them as utility models lets /v1/systemone and
// /v1/decisions route them while chat endpoints reject them cleanly.
func (p *Provider) ListModels(ctx context.Context) (*core.ModelsResponse, error) {
	var upstream struct {
		Object string            `json:"object"`
		Data   []openCodeGoModel `json:"data"`
	}
	if err := p.Do(ctx, llmclient.Request{
		Method:   http.MethodGet,
		Endpoint: "/models",
	}, &upstream); err != nil {
		return nil, core.MarkModelListingUnsupported(err)
	}
	object := strings.TrimSpace(upstream.Object)
	if object == "" {
		object = "list"
	}
	models := make([]core.Model, 0, len(upstream.Data))
	for _, entry := range upstream.Data {
		id := strings.TrimSpace(entry.ID)
		if id == "" {
			continue
		}
		modelObject := strings.TrimSpace(entry.Object)
		if modelObject == "" {
			modelObject = "model"
		}
		ownedBy := strings.TrimSpace(entry.OwnedBy)
		if ownedBy == "" {
			ownedBy = "opencode"
		}
		models = append(models, core.Model{
			ID:       id,
			Object:   modelObject,
			OwnedBy:  ownedBy,
			Created:  entry.Created,
			Metadata: openCodeGoMetadata(entry),
		})
	}
	return &core.ModelsResponse{Object: object, Data: models}, nil
}

// openCodeGoMetadata maps an OpenCode Go model entry onto the gateway's model
// metadata. Decision models have no generation mode and are categorized as
// utility, matching the jev provider and OpenRouter's decision models.
func openCodeGoMetadata(m openCodeGoModel) *core.ModelMetadata {
	modes := openCodeGoModes(m)
	var categories []core.ModelCategory
	if len(modes) > 0 {
		categories = core.CategoriesForModes(modes)
	} else if strings.EqualFold(strings.TrimSpace(m.Type), "decision") || hasSystemOneAPI(m.API) {
		categories = []core.ModelCategory{core.CategoryUtility}
	}

	capabilities := openCodeGoCapabilities(m)
	pricing := openCodeGoPricing(m.Cost)
	meta := &core.ModelMetadata{
		DisplayName:  strings.TrimSpace(m.Name),
		Description:  strings.TrimSpace(m.Description),
		Family:       strings.TrimSpace(m.Family),
		Modes:        modes,
		Categories:   categories,
		Capabilities: capabilities,
		Pricing:      pricing,
	}
	if m.Limit.Context > 0 {
		contextWindow := m.Limit.Context
		meta.ContextWindow = &contextWindow
	}
	if m.Limit.Output > 0 {
		maxOutput := m.Limit.Output
		meta.MaxOutputTokens = &maxOutput
	}
	if meta.DisplayName == "" && meta.Description == "" && meta.Family == "" &&
		len(meta.Modes) == 0 && len(meta.Categories) == 0 && meta.ContextWindow == nil &&
		meta.MaxOutputTokens == nil && len(meta.Capabilities) == 0 && meta.Pricing == nil {
		return nil
	}
	return meta
}

// openCodeGoModes maps the model type onto gateway generation modes. A
// decision model has no mode: it answers only the decision endpoints.
func openCodeGoModes(m openCodeGoModel) []string {
	switch strings.ToLower(strings.TrimSpace(m.Type)) {
	case "chat":
		return []string{"chat"}
	case "embedding":
		return []string{"embedding"}
	case "image":
		return []string{"image_generation"}
	case "video":
		return []string{"video_generation"}
	case "transcription":
		return []string{"audio_transcription"}
	case "speech":
		return []string{"audio_speech"}
	default:
		return nil
	}
}

func hasSystemOneAPI(api map[string]json.RawMessage) bool {
	_, ok := api["systemone"]
	return ok
}

func openCodeGoCapabilities(m openCodeGoModel) map[string]bool {
	var capabilities map[string]bool
	if m.Capabilities.Tools.Supported {
		capabilities = providers.SetCapability(capabilities, "tools", true)
	}
	if m.Capabilities.Reasoning.Supported {
		capabilities = providers.SetCapability(capabilities, "reasoning", true)
	}
	if m.Capabilities.StructuredOutput {
		capabilities = providers.SetCapability(capabilities, "structured_output", true)
	}
	modalities := make([]string, 0, len(m.Modalities.Input))
	for _, modality := range m.Modalities.Input {
		modalities = append(modalities, inputModalityBase(modality))
	}
	return providers.CapabilitiesFromInputModalities(capabilities, modalities)
}

// inputModalityBase turns MIME-typed modalities such as "image/png" and
// "application/pdf" into the base names the catalog capabilities use
// ("image", "pdf", "audio", "video").
func inputModalityBase(modality string) string {
	modality = strings.ToLower(strings.TrimSpace(modality))
	switch modality {
	case "application/pdf":
		return "pdf"
	}
	if base, _, ok := strings.Cut(modality, "/"); ok {
		return base
	}
	return modality
}

// openCodeGoPricing converts OpenCode Go's per-million-token USD rates into
// the gateway's pricing shape. Cache write can be either a scalar rate or a
// per-TTL map; only the scalar is a single default cache-write price.
func openCodeGoPricing(cost openCodeGoCost) *core.ModelPricing {
	pricing := &core.ModelPricing{Currency: "USD"}
	hasPrice := false
	if rate, ok := validPrice(cost.Text.Input.Price); ok {
		pricing.InputPerMtok = &rate
		hasPrice = true
	}
	if rate, ok := validPrice(cost.Text.Output.Price); ok {
		pricing.OutputPerMtok = &rate
		hasPrice = true
	}
	if rate, ok := rawPrice(cost.Text.Input.Cache.Read); ok {
		pricing.CachedInputPerMtok = &rate
		hasPrice = true
	}
	if rate, ok := rawPrice(cost.Text.Input.Cache.Write); ok {
		pricing.CacheWritePerMtok = &rate
		hasPrice = true
	}
	if rate, ok := validPrice(cost.Audio.Input.Price); ok {
		pricing.AudioInputPerMtok = &rate
		hasPrice = true
	}
	if !hasPrice {
		return nil
	}
	return pricing
}

func validPrice(price *float64) (float64, bool) {
	if price == nil || *price < 0 || math.IsNaN(*price) || math.IsInf(*price, 0) {
		return 0, false
	}
	return *price, true
}

func rawPrice(raw json.RawMessage) (float64, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] == '{' || trimmed[0] == '[' {
		return 0, false
	}
	var price float64
	if err := json.Unmarshal(trimmed, &price); err != nil {
		return 0, false
	}
	if price < 0 || math.IsNaN(price) || math.IsInf(price, 0) {
		return 0, false
	}
	return price, true
}
