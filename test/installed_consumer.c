/* Xlm Rose: installed-consumer check (make install-check).
 *
 * Built as C11 and as C++ against the installed header only, and linked
 * against the installed static and shared libraries. Needs no model. */
#include <xlm.h>

#include <stdio.h>
#include <string.h>

#ifndef XLM_EXPECT_VERSION
#error "define XLM_EXPECT_VERSION"
#endif

static int failures;

static void expect(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "installed consumer: %s\n", what);
        failures++;
    }
}

int main(void) {
    expect(xlm_api_version() == XLM_API_VERSION, "api version");
    expect(strcmp(xlm_version(), XLM_EXPECT_VERSION) == 0, "library version");
    expect(strcmp(xlm_status_string(XLM_OK), xlm_status_string(XLM_ERROR_IO)) != 0,
           "status strings");

    xlm_model_options mo = XLM_MODEL_OPTIONS_INIT;
    xlm_model *model = (xlm_model *)&mo; /* must be cleared on failure */
    xlm_status s = xlm_model_load("/nonexistent/xlm-rose-model", &mo, &model);
    expect(s != XLM_OK && model == NULL, "model load of a missing directory fails");
    expect(xlm_last_error()[0] != '\0', "last error is set");

    xlm_session_options so = XLM_SESSION_OPTIONS_INIT;
    xlm_session *session = NULL;
    expect(xlm_session_create(NULL, &so, &session) == XLM_ERROR_INVALID_ARGUMENT && !session,
           "session without a model is rejected");

    xlm_embed_options eo = XLM_EMBED_OPTIONS_INIT;
    xlm_rerank_options ro = XLM_RERANK_OPTIONS_INIT;
    xlm_tokenize_options to = XLM_TOKENIZE_OPTIONS_INIT;
    expect(eo.struct_size == sizeof eo && ro.struct_size == sizeof ro &&
               to.struct_size == sizeof to,
           "option initializers");

    xlm_model_free(NULL);
    xlm_session_free(NULL);
    if (failures)
        return 1;
    printf("installed consumer: %s (API %u) OK\n", xlm_version(), xlm_api_version());
    return 0;
}
