*************
Documentation
*************

Sphinx Autobuilds the Testbed
=============================

Here are the steps to set up Sphinx autobuilds so that you can check your documentation edits live.

1. First, navigate to your ``Cybersecurity-Project-2026`` root directory and activate your environment. For example,

.. code-block:: bash

    $ source .venv/bin/activate

2. Next, tell `sphinx` to build the docs

.. code-block:: bash

    (Cybersecurity-Project-2026) $ sphinx-autobuild docs/source docs/build --port 8000

3. In a separate shell, log into `cs578-testbed` with

.. code-block:: bash

    $ ssh -L 8000:localhost:8000 {{USERNAME}}@cs578-testbed.duckdns.org

4. Navigate to `http://localhost:8000/` in your local browser

You may now make changes in the `Cybersecurity-Project-2026/docs/` directory and see the live changes in your browser. To close the server, simply `CTRL+C`.

Docstring Format
================

All Python functions must contain a docstring which follows the NumPy convention. You can learn more about this convention here: https://numpydoc.readthedocs.io/en/latest/format.html

Mermaid Diagrams
================

Diagrams can be directly in these text files by using the `sphinxcontrib-mermaid` package. Here's an example:

.. mermaid::

    flowchart LR
        A[Item 1] --> B[Item 2]
        B --> C[Item 3]

To learn more, see the `package documentation <https://sphinxcontrib-mermaid-demo.readthedocs.io/en/latest/>`_. Mermaid also offers an `online editor <https://mermaid.live>`_ which can be used to design diagrams.