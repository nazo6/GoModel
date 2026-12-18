package opencodego

import (
	"context"

	"github.com/enterpilot/gomodel/internal/core"
	"github.com/enterpilot/gomodel/internal/providers/systemone"
)

var _ core.DecisionsProvider = (*Provider)(nil)

// Decisions answers an OpenAI Decisions request for OpenCode Go's System One
// decision models (Jev), translating the request and the answer both ways;
// see systemone.AnswerDecisions. The gateway sends only decision models here,
// not OpenCode Go's chat models.
func (p *Provider) Decisions(ctx context.Context, req *core.PassthroughRequest) (*core.PassthroughResponse, error) {
	return systemone.AnswerDecisions(ctx, req, p.Passthrough, systemone.Options{ProviderType: "opencode_go"})
}
