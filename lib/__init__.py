# -*- coding: utf-8 -*-
"""FedGTFP shared library package.

Marks ``lib/`` as a REGULAR package (not an implicit namespace package) so that
imports like ``from lib.geographic_partition import GeographicPartitioner``
resolve deterministically to THIS directory. Without this file, ``lib`` is only
an implicit namespace package, and any stray ``lib/`` earlier/later on
``sys.path`` (e.g. a vendored baseline repo, the script directory, or a
site-packages entry) can shadow it and cause
``ModuleNotFoundError: No module named 'lib.<submodule>'``.
"""
