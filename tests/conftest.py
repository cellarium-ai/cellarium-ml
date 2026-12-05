# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import urllib.request


def pytest_configure(config):
    # EBI (www.ebi.ac.uk) returns 403 Forbidden for requests carrying Python's
    # default "Python-urllib/x.y" User-Agent. scanpy.datasets.ebi_expression_atlas
    # first calls a bare urlopen() on the experiment page (sniff_url), which uses
    # the global opener, so give that opener a User-Agent. This matches the
    # header scanpy's own _download() already sends for the data files.
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-agent", "scanpy-user")]
    urllib.request.install_opener(opener)
