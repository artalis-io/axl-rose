/* Axl Rose: installed-consumer check (make install-check).
 *
 * Built as C11 and as C++ against the installed header only, and linked
 * against the installed static and shared libraries. Needs no model. */
#include <axl.h>

#include <stdio.h>
#include <string.h>

#ifndef AXL_EXPECT_VERSION
#error "define AXL_EXPECT_VERSION"
#endif

static int failures;

static void expect(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "installed consumer: %s\n", what);
        failures++;
    }
}

int main(void) {
    expect(axl_api_version() == AXL_API_VERSION, "api version");
    expect(strcmp(axl_version(), AXL_EXPECT_VERSION) == 0, "library version");
    expect(strcmp(axl_status_string(AXL_OK), axl_status_string(AXL_ERROR_IO)) != 0,
           "status strings");

    axl_model_options mo = AXL_MODEL_OPTIONS_INIT;
    axl_model *model = (axl_model *)&mo; /* must be cleared on failure */
    axl_status s = axl_model_load("/nonexistent/axl-rose-model", &mo, &model);
    expect(s != AXL_OK && model == NULL, "model load of a missing directory fails");
    expect(axl_last_error()[0] != '\0', "last error is set");

    axl_session_options so = AXL_SESSION_OPTIONS_INIT;
    axl_session *session = NULL;
    expect(axl_session_create(NULL, &so, &session) == AXL_ERROR_INVALID_ARGUMENT && !session,
           "session without a model is rejected");

    axl_embed_options eo = AXL_EMBED_OPTIONS_INIT;
    axl_rerank_options ro = AXL_RERANK_OPTIONS_INIT;
    axl_tokenize_options to = AXL_TOKENIZE_OPTIONS_INIT;
    expect(eo.struct_size == sizeof eo && ro.struct_size == sizeof ro &&
               to.struct_size == sizeof to,
           "option initializers");

    axl_model_free(NULL);
    axl_session_free(NULL);
    if (failures)
        return 1;
    printf("installed consumer: %s (API %u) OK\n", axl_version(), axl_api_version());
    return 0;
}
