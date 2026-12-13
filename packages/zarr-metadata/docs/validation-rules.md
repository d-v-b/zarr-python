# What the readers check

The readers and model constructors enforce the declared document
structure. They also check a small set of consistency rules that need no
context. For example:

- fixed format literals
  ([`zarr_format`](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#zarr-format)
  and
  [`node_type`](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#node-type)),
- non-negative
  [dimensions](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#array-metadata-shape),
- one
  [`dimension_names`](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#dimension-names)
  entry per array dimension.

## Extension points

In a v3 document, the readers also check each
[extension point](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#extension-points):

- the data type,
- the chunk grid,
- the chunk key encoding,
- each codec,
- each storage transformer.

The definition that claims a name in the context checks that extension
point. The context is `CORE_AND_EXTENSIONS_CONTEXT` unless you pass a
`context`.

- If the definition rejects a configuration, the reader rejects it too.
- A configuration key the definition does not declare is reported as
  `unknown_key`.
- If no definition claims a name, the reader checks only the declaration's
  envelope: its `name`, its `must_understand`, that its `configuration` is
  an object, and that it has no other key. Of the configuration it checks
  only that each value has a JSON type and is nested no deeper than the
  limit below. The consumer decides whether to support the extension.

The [Context](context.md) page shows this with an example.

## Checks across the document

Some checks relate one part of a v3 document to another:

- The
  [fill value](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#fill-value)
  is checked against the data type the document names. The data type's
  definition does this check.
- The
  [chunk grid](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#chunk-grids)
  is checked against the shape. The grid's definition does this check.
- The codecs are checked as a
  [pipeline](https://github.com/zarr-developers/zarr-specs/blob/v3.1.0/docs/v3/core/index.rst#L931-L1024).
  In order, each codec's definition checks the codec against the chunk it
  receives. This includes a
  [shard's](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/codecs/sharding-indexed/index.html#configuration-parameters)
  inner codecs and index codecs.

These checks, and the check of `dimension_names` against the shape,
compare one member with another. They run only on a document in which:

- each member the spec requires is present, and each member the spec
  defines has the type its TypedDict gives it;
- each data type, chunk grid, chunk key encoding, codec and storage
  transformer that a member holds directly is a declaration: a name, or
  an object with a `name` and, if it writes a `configuration`, an object
  there. Every value in it has a JSON type and is nested no deeper than
  the limit below.

For any other document the reader reports what is wrong with each member
and each declaration on its own, and does not compare them. Its codecs
are not read as a pipeline, so their order is not checked either. Fixing
those problems can then show a problem between two members.

Any other problem inside a declaration does not stop these checks: a
`level` out of range, a key the configuration does not declare, a
`must_understand` that is not a boolean. Neither does a problem in a member the spec does
not define. The declaration is compared as the context read it, and one
the context refused says nothing about the members it is compared with.

The readers do no arithmetic on element values. For example, they do not
check whether a fill value survives a `cast_value` round trip.

## Non-finite numbers

The package checks that a float is finite only in a fill value and in a
codec scalar written like one. A bound on a member also excludes `NaN`
and the infinity on the bounded side.
Everywhere else a float may be NaN or an infinity. Neither spec allows
such a number, so the package can accept, and write, a document that a
strict JSON parser rejects.

- **What the specs say.** The v3 spec defines a metadata document with
  [the types of RFC 8259](https://github.com/zarr-developers/zarr-specs/blob/v3.1.0/docs/v3/core/index.rst?plain=1#L450-L457),
  and the v2 spec says the metadata
  [is encoded using JSON](https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html#metadata).
  RFC 8259
  [does not permit](https://datatracker.ietf.org/doc/html/rfc8259#section-6)
  `NaN` or an infinity as a number. So text that holds the bare token
  `NaN`, `Infinity` or `-Infinity` is not JSON, and a strict JSON parser
  rejects the whole document.
- **Why such documents exist.** Python's `json` module reads and writes
  the three tokens unless it is told not to. zarr-python writes metadata
  with it. Of the zarr-python 3 releases, only 3.1.0 turns the tokens
  off for every file. The others store an attribute that is NaN as the
  bare token, in some files or in all.
- **What the package accepts.** The readers take values that a JSON
  parser has already produced, so they see a float, not text. They
  accept a float that is not finite in `attributes`, in a member the
  document's type does not declare, in the configuration and the fill
  value of a declaration that nothing in the context reads, and in a
  member typed `float` or `JSONValue`. A bound on a `float` member
  excludes `NaN`, and the infinity on the bounded side. `check` from
  `zarr_metadata.typed_json` does the same.
- **Where the floats come from.** `from_key_value` parses bytes with
  `json.loads` and its defaults. That reads the three tokens. It also
  reads a number too large for a float, such as `1e999`, as an infinity,
  although that text is JSON.
- **What the package writes.** `to_key_value` writes each of those floats
  back as the bare token, unless the writer's `allow_nan` setting is off.
  Then it raises `ValueError` and writes nothing.
- **How to refuse them.** Parse the text yourself and give the value to
  a reader or to `from_json`. With `json.loads`, pass a `parse_constant`
  that raises, which refuses the tokens, and a `parse_float` that raises
  for a number such as `1e999`. `from_key_value` has no setting for this.

A fill value is a separate matter. The fill value of a float data type
may be NaN or an infinity, and both specs give that value a spelling
that is JSON: the strings `"NaN"`, `"Infinity"` and `"-Infinity"`
([v2](https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html#fill-value-encoding),
[v3](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/data-types/index.html#permitted-fill-values)).
The readers accept those strings. They report a float that is NaN or an
infinity as a problem, whether the text held a bare token or a number
such as `1e999`, which `json.loads` reads as an infinity. They accept a
finite number that is too large for the data type, such as `1e39` for
`float32`, and an integer of any size. The v3 spec says a number is
"rounded to the nearest representable value". The v2 spec does not say,
and there the package accepts the same by its own choice.
These rules cover a float fill value, each component of a complex one, a
float field of a struct's fill value, and a codec scalar written like a
fill value, such as `scale_offset`'s `scale` and `offset`. Each data
type's definition makes this check, so an extension data type decides
for its own fill value. The [repair readers](repair.md) replace such a
float with the string in a v2 fill value, and in the fill value of an
array in a v3 group's consolidated metadata. They do not change a codec
scalar.

## Rules that stored documents break, and choices the package makes

Some of these rules are the spec's, and writers have broken them. Others
are the package's own choice. Each entry says which.

**A reader walks at most 256 levels of nesting.**

- This limit is the package's own choice. Neither spec limits nesting.
- A value nested deeper is an `invalid_value` problem at the first level
  past the limit, wherever it is.
- Measured on Python 3.11 and 3.14, reading a document at the limit uses
  up to two stack frames per level, about 515 in all. `copy.deepcopy` of
  a model uses up to three per level on Python 3.11, about 770 in all,
  and two on Python 3.14.
- So reading a document at the limit uses about half of the interpreter's
  default recursion limit, and copying one on Python 3.11 about three
  quarters. The rest is left for the caller.

**`consolidated_metadata: null` is a problem.**

- This rule is the spec's. Text merged into the core spec after v3.1.0
  [requires an object](https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L802-L816)
  on a group: "If present, its value MUST be a JSON object". The
  definition that reads the member, which `CORE_CONTEXT` holds, accepts
  only an object.
- zarr-python 3.0.0 through 3.1.3 wrote it.
- The [repair readers](repair.md) remove the key before reading.

**An extension name must follow the spec's
[naming rule](https://github.com/zarr-developers/zarr-specs/blob/v3.1.0/docs/v3/core/index.rst#L1571-L1607)**,
`^[a-z][a-z0-9-_.]+$`, or be a URI.

- This rule is the spec's. Earlier versions of the spec required URIs,
  and it says URI names "are still permitted".
- Any other name is rejected before any definition is consulted.
- So `""` and `"foo/bar"` are problems, not unknown extensions.
- What counts as a URI is the package's own choice: a scheme, a colon,
  and one or more URI characters. So the package accepts `"foo:bar"`,
  which the spec lists as an invalid name.

**A codec or a storage transformer may say `must_understand: false`.
A data type, a chunk grid and a chunk key encoding may not.**

- The
  [core spec](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#must-understand)
  says so: "An extension object MAY explicitly set `must_understand=False`
  if implementations can ignore its presence", and this "is not supported
  for the following extension points: data type, chunk grid, and chunk key
  encoding". It does not say what a reader that understands the
  declaration does with it, or how a writer writes it back. The rest of
  this entry is what the package does.
- A codec or a storage transformer that says it is read like any other.
  If a definition in the context claims its name, its configuration is
  checked, and a problem in it is reported. A codec the context claims is
  read as part of the `codecs` list, and the checks across the list
  apply to it.
- The declaration's `must_understand` is then `False`.
  `unclaimed_declarations` leaves the declaration out when nothing in the
  context claims it, and leaves out every declaration inside one that
  says it.
- The member is kept wherever the declaration is written, also by
  `canonicalize`. A reader that does not understand the declaration may
  ignore it only when the member is there. So a declaration that says it
  does not equal the same declaration without it. A Zarr v3.0 reader does
  not accept the member in `codecs`.
- The package does not check that ignoring the declaration is safe. That
  is the writer's statement.
- `read_node_metadata_v3` does not check what is left of a `codecs` list
  once a codec is ignored. A list whose only array -> bytes codec is
  unclaimed and may be ignored has no problem there.
  `read_openable_node_metadata_v3` does check it. It reads the document a
  second time without each codec or storage transformer in a list that a
  reader that understands the context ignores. Those are the ones that
  may be ignored and that the context does not claim, and the one that
  may be ignored and most closely holds a declaration the reader must
  understand and the context does not claim. A codec the context claims
  is not ignored otherwise. Nothing is taken from inside a declaration
  that is itself ignored, and a declaration that holds a value that is
  not JSON, or is nested deeper than the limit below, stays where it is.
  Each problem only that reading has is reported.
  Its message names what was left out, as in `..., with 'acme.x' ignored`.
  The second reading follows the rules of the first. So it does not
  compare the members of a document in which a member is missing or has
  the wrong type, or read its codecs as a pipeline
  ([Checks across the document](#checks-across-the-document)). Such a
  problem of the codecs that are left shows only once that member is
  fixed.
- On an unknown top-level member, the same member lets a reader skip
  that member.

**A v3 `regular` chunk grid's chunk lengths must be at least 1**, even
along a dimension of length 0.

- The package is stricter than the v3.1.0 spec here. The v3.1.0
  [core spec](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#concepts-and-terminology)
  says only: "The chunk shape elements are non-zero when the
  corresponding dimensions of the arrays have non-zero length." It does
  not forbid a chunk length of 0 along a dimension of length 0. So the
  package refuses a document that v3.1.0 does not forbid.
- The
  [regular grid spec](https://zarr-specs.readthedocs.io/en/latest/v3/chunk-grids/regular-grid/index.html#description)
  now says "Chunk sizes must be greater than zero".
  [zarr-specs#379](https://github.com/zarr-developers/zarr-specs/pull/379)
  added that sentence after v3.1.0. The package follows it.
- zarr-python 3.0 and 3.1 wrote a chunk length of 0 for an empty
  dimension.

**A v2 datetime or timedelta dtype must have a unit**, as in `<M8[ns]`.

- This rule is the spec's. The
  [v2 spec](https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html#data-type-encoding)
  says these dtypes "MUST also include the units within square brackets".
- zarr-python 3 releases through 3.4.2 write `<M8` or `<m8` for a NumPy
  `datetime64` or `timedelta64` with no unit. The package refuses those
  dtypes. It accepts `<M8[generic]` and `<m8[generic]`.
- A codec's dtype parameter may leave out the unit. An example is the
  `dtype` of a `delta` filter. Numcodecs writes it that way and runs it.

**A v2 codec's dtype parameter is checked against the core v2 data
types**, whatever context the array is read in.

- This rule is the package's own choice. The v2 spec requires only an
  `id` in a codec's configuration.
- Numcodecs reads the parameter with NumPy.
- So a context that widens a data type does not widen what a codec's dtype
  parameter may be. For example, a context that reads `<f16` as a dtype
  still refuses it as a codec's dtype parameter.
