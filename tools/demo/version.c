/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* ----------------------------------------------------------------------
 * Project:      Aidget
 * Title:        version.c
 * Description:  Standalone host-side runtime version example.
 *               Does not depend on any converted model header.
 *
 * Date:         January 1, 2025
 * Revision:     V.1.2
 * -------------------------------------------------------------------- */

#include <stdio.h>
#include "aidget.h"

int main(void) {
    const char *aidget_version = aidget_get_version();
    printf("aidget_version = %s\n", aidget_version);
    printf("Runtime version example.\n"
           "Convert a model, then build with MODEL=<name>, e.g.:\n"
           "  python tools/converter/converter.py <model.tflite> <name>\n"
           "  make MODEL=<name>\n");
    return 0;
}
