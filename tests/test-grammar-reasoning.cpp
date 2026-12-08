#include "sampling.h"
#include "llama.h"
#include "common.h"
#include "arg.h"
#include "log.h"

#include <cstdio>
#include <string>
#include <vector>

// Tests that a user grammar (the "grammar" API field) constrains the answer and not the reasoning
// block ahead of it: it is held back while the block is open and starts on the token after it.
//
// Runs on the dummy model of test-llama-archs, whose token i reads as i in hex (token 5 is "5", token 86 "56").

static const llama_token TOK_START = 1;  // opens the reasoning block
static const llama_token TOK_END   = 2;  // closes it
static const llama_token TOK_FREE  = 9;  // text the grammar rejects
static const llama_token TOK_A     = 5;  // the grammar's first token
static const llama_token TOK_B     = 6;  // and its second

static int n_failed = 0;

struct harness {
    llama_context *    ctx;
    int                n_vocab;
    common_sampler_ptr smpl;
    bool               grammar_first;

    // samples with the model all but certain of `wanted`, and accepts the result. The grammar's own tokens come
    // next, so that what it falls back to is the one token and not another that reads the same way ("56").
    llama_token next(llama_token wanted) {
        std::vector<float> logits(n_vocab, 0.0f);
        logits[TOK_A]  = 20.0f;
        logits[TOK_B]  = 20.0f;
        logits[wanted] = 50.0f;
        const llama_token id = common_sampler_sample(smpl.get(), ctx, -1, grammar_first, logits.data());
        common_sampler_accept(smpl.get(), id, true);
        return id;
    }
};

static void expect(const char * what, llama_token got, llama_token want) {
    if (got != want) {
        fprintf(stderr, "FAIL: %s: got token %d, expected %d\n", what, got, want);
        n_failed++;
    }
}

static harness make(llama_model * model, llama_context * ctx, bool grammar_first) {
    common_params_sampling sampling;
    sampling.seed     = 18;
    sampling.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
    sampling.temp     = 1.0f;
    sampling.grammar  = { COMMON_GRAMMAR_TYPE_USER, "root ::= \"5\" \"6\"" };
    sampling.reasoning_budget_start  = { TOK_START };
    sampling.reasoning_budget_end    = { { TOK_END } };
    sampling.reasoning_budget_forced = { TOK_END };

    harness h;
    h.ctx           = ctx;
    h.n_vocab       = llama_vocab_n_tokens(llama_model_get_vocab(model));
    h.smpl          = common_sampler_ptr(common_sampler_init(model, sampling));
    h.grammar_first = grammar_first;
    GGML_ASSERT(h.smpl);
    return h;
}

static void test_all(llama_model * model, llama_context * ctx, bool grammar_first) {
    // the model opens a reasoning block itself: the grammar lets the start tag through, leaves the
    // block alone and takes over after the end tag
    {
        harness h = make(model, ctx, grammar_first);
        expect("start tag is let through", h.next(TOK_START), TOK_START);
        expect("reasoning is free (1)",    h.next(TOK_FREE),  TOK_FREE);
        expect("reasoning is free (2)",    h.next(TOK_A),     TOK_A);
        expect("end tag is let through",   h.next(TOK_END),   TOK_END);
        expect("answer follows grammar",   h.next(TOK_FREE),  TOK_A);
        expect("no second block mid-way",  h.next(TOK_START), TOK_B);
    }

    // no reasoning block: the grammar applies from the first token
    {
        harness h = make(model, ctx, grammar_first);
        expect("answer follows grammar (1)", h.next(TOK_FREE),  TOK_A);
        expect("start tag after the answer began is rejected", h.next(TOK_START), TOK_B);
    }

    // a block the chat template opened (the start tag is fed as the generation prompt is)
    {
        harness h = make(model, ctx, grammar_first);
        common_sampler_accept(h.smpl.get(), TOK_START, true);
        expect("reasoning is free",      h.next(TOK_FREE), TOK_FREE);
        expect("end tag is let through", h.next(TOK_END),  TOK_END);
        expect("answer follows grammar", h.next(TOK_FREE), TOK_A);
        expect("answer follows grammar", h.next(TOK_FREE), TOK_B);
    }

    // a clone carries the state along
    {
        harness h = make(model, ctx, grammar_first);
        h.next(TOK_START);
        harness c { ctx, h.n_vocab, common_sampler_ptr(common_sampler_clone(h.smpl.get())), grammar_first };
        expect("clone: reasoning is free",      c.next(TOK_FREE), TOK_FREE);
        expect("clone: end tag",                c.next(TOK_END),  TOK_END);
        expect("clone: answer follows grammar", c.next(TOK_FREE), TOK_A);
    }
}

int main(int argc, char ** argv) {
    common_params params;
    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    llama_backend_init();

    params.sampling.backend_sampling = false;
    auto llama_init = common_init_from_params(params);

    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (!model || !ctx) {
        LOG_ERR("failed to initialize model and context\n");
        return 1;
    }

    test_all(model, ctx, false);
    test_all(model, ctx, true);

    llama_backend_free();

    if (n_failed > 0) {
        fprintf(stderr, "%d check(s) failed\n", n_failed);
        return 1;
    }
    printf("OK\n");
    return 0;
}
