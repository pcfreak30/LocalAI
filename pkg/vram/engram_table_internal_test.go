package vram

import (
	"context"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

type perURIMetaReader struct {
	metas map[string]*GGUFMeta
	calls int
}

func (r *perURIMetaReader) ReadMetadata(_ context.Context, uri string) (*GGUFMeta, error) {
	r.calls++
	return r.metas[uri], nil
}

var _ = Describe("a per-layer embedding table in the weights file", func() {
	const gib = uint64(1) << 30
	const ctxLen = uint32(8192)

	backbone := func(bytes uint64) modelProfile {
		return modelProfile{ggufSize: bytes, meta: &GGUFMeta{BlockCount: 40, EmbeddingLength: 5120}}
	}
	withTable := func(bytes, table uint64) modelProfile {
		return modelProfile{ggufSize: bytes, meta: &GGUFMeta{BlockCount: 40, EmbeddingLength: 5120, PerLayerEmbeddingBytes: table}}
	}

	// It counts towards the model's size and none of its VRAM residency, so the
	// device figure is the same as the same file without the table.
	It("is not billed to the device", func() {
		Expect(computeVRAM(withTable(40*gib, 20*gib), ctxLen, EstimateOptions{})).
			To(Equal(computeVRAM(backbone(20*gib), ctxLen, EstimateOptions{})))
	})

	// A partial offload bills the device a share of the layers, and the table is
	// in none of them.
	It("is not billed on the device share of a partial offload either", func() {
		opts := EstimateOptions{GPULayers: 20}
		Expect(computeVRAM(withTable(40*gib, 20*gib), ctxLen, opts)).
			To(Equal(computeVRAM(backbone(20*gib), ctxLen, opts)))
	})

	// Headers come from an untrusted file: a table larger than the file it sits
	// in must leave nothing to bill, not a wrapped-around size.
	It("cannot underflow when the header overstates the table", func() {
		Expect(computeVRAM(withTable(40*gib, 80*gib), ctxLen, EstimateOptions{})).
			To(Equal(computeVRAM(withTable(40*gib, 40*gib), ctxLen, EstimateOptions{})))
	})

	It("leaves a model without the table on the whole file size", func() {
		Expect(computeVRAM(backbone(40*gib), ctxLen, EstimateOptions{})).
			To(BeNumerically(">", computeVRAM(withTable(40*gib, 20*gib), ctxLen, EstimateOptions{})))
	})
})

var _ = Describe("the per-layer embedding table of a multi-file model", func() {
	const gib = int64(1) << 30
	tableBytes := uint64(gib) * 20
	const ctxLen = uint32(8192)
	ctx := context.Background()

	files := []FileInput{{URI: "shard-00001.gguf", Size: 20 * gib}, {URI: "shard-00002.gguf", Size: 20 * gib}}
	reader := func() *perURIMetaReader {
		return &perURIMetaReader{metas: map[string]*GGUFMeta{
			"shard-00001.gguf": {BlockCount: 40, EmbeddingLength: 5120},
			// The table can sit in any file of the model, not only the first.
			"shard-00002.gguf": {BlockCount: 40, EmbeddingLength: 5120, PerLayerEmbeddingBytes: tableBytes},
		}}
	}

	It("is found in a later file and left out of the device figure", func() {
		multi, err := EstimateMultiContext(ctx, files, []uint32{ctxLen}, EstimateOptions{}, nil, reader())
		Expect(err).ToNot(HaveOccurred())

		bare := modelProfile{ggufSize: uint64(20 * gib), meta: &GGUFMeta{BlockCount: 40, EmbeddingLength: 5120}}
		Expect(multi.Estimates["8192"].VRAMBytes).To(Equal(computeVRAM(bare, ctxLen, EstimateOptions{})))
		// The table is still part of the model on disk.
		Expect(multi.SizeBytes).To(Equal(uint64(40 * gib)))
	})

	It("leaves the architecture to the first file", func() {
		r := reader()
		r.metas["shard-00002.gguf"] = &GGUFMeta{BlockCount: 12, EmbeddingLength: 4096, PerLayerEmbeddingBytes: tableBytes}

		multi, err := EstimateMultiContext(ctx, files, []uint32{ctxLen}, EstimateOptions{}, nil, r)

		Expect(err).ToNot(HaveOccurred())
		Expect(multi.Meta.BlockCount).To(Equal(uint32(40)))
		Expect(multi.Meta.EmbeddingLength).To(Equal(uint32(5120)))
	})

	// One file is the common case, and it must not pay for a header read it does
	// not need; a split model pays one per file it has.
	It("reads one header for a one-file model", func() {
		r := reader()
		_, err := EstimateMultiContext(ctx, files[:1], []uint32{ctxLen}, EstimateOptions{}, nil, r)

		Expect(err).ToNot(HaveOccurred())
		Expect(r.calls).To(Equal(1))
	})

	It("reads every file of a split model", func() {
		r := reader()
		_, err := EstimateMultiContext(ctx, files, []uint32{ctxLen}, EstimateOptions{}, nil, r)

		Expect(err).ToNot(HaveOccurred())
		Expect(r.calls).To(Equal(len(files)))
	})
})
