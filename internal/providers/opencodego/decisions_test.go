package opencodego

import (
	"context"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/enterpilot/gomodel/internal/core"
	"github.com/enterpilot/gomodel/internal/providers/providertest"
)

func decide(t *testing.T, provider *Provider, body string) (*core.PassthroughResponse, error) {
	t.Helper()
	return provider.Decisions(context.Background(), &core.PassthroughRequest{
		Method:   http.MethodPost,
		Endpoint: "decisions",
		Model:    "jev-1.14",
		Body:     io.NopCloser(strings.NewReader(body)),
		Headers:  http.Header{"Content-Type": {"application/json"}},
	})
}

// OpenCode Go serves Jev through System One, so a Decisions request reaches
// its systemone route with the Go key and the answer comes back in OpenAI's
// shapes.
func TestDecisions_TranslatesThroughOpenCodeGoSystemOneRoute(t *testing.T) {
	server, capture := providertest.JSONServer(t, http.StatusOK,
		`{"model":"jev-1.14","answers":{"refund":{"type":"noul","noul":0.9}},"usage":{"input_tokens":20,"output_tokens":2,"cost":0.00001}}`)
	provider := newTestProvider(server.URL+"/zen/go/v1", server.Client())

	resp, err := decide(t, provider, `{"model":"jev-1.14","input":"Refund please","questions":[{"type":"predicate","name":"refund","instructions":"Refund?"}]}`)
	require.NoError(t, err)
	defer resp.Body.Close()

	sent := capture.Last(t)
	assert.Equal(t, "/zen/go/v1/systemone", sent.Path)
	assert.Equal(t, "Bearer sk-opencode", sent.Header.Get("Authorization"))
	assert.Equal(t, "application/json", sent.Header.Get("Content-Type"))
	assert.JSONEq(t, `{"model":"jev-1.14","state":"Refund please","questions":{"refund":{"type":"noul","instructions":"Refund?"}}}`, string(sent.Body))
	got, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	assert.Contains(t, string(got), `{"name":"refund","type":"predicate","probability":0.9}`)
	assert.Contains(t, string(got), `"cost":0.00001`, "OpenCode Go's reported charge survives translation, for usage accounting")
}
