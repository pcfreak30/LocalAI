package vram_test

import (
	"context"

	. "github.com/mudler/LocalAI/pkg/vram"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

var _ = Describe("EstimateMultiContext with a per-layer embedding table", func() {
	const gib = int64(1) << 30
	ctx := context.Background()
	uri := "http://a/hybrid.gguf"
	files := []FileInput{{URI: uri, Size: 40 * gib}}
	sizes := fakeSizeResolver{uri: 40 * gib}
	table := &GGUFMeta{BlockCount: 40, EmbeddingLength: 5120, PerLayerEmbeddingBytes: 20 * uint64(gib)}
	backbone := &GGUFMeta{BlockCount: 40, EmbeddingLength: 5120}

	It("sizes the device for the weights the loader holds there", func() {
		withTable, err := EstimateMultiContext(ctx, files, []uint32{8192}, EstimateOptions{}, sizes, fakeGGUFReader{uri: table})
		Expect(err).ToNot(HaveOccurred())
		without, err := EstimateMultiContext(ctx, files, []uint32{8192}, EstimateOptions{}, sizes, fakeGGUFReader{uri: backbone})
		Expect(err).ToNot(HaveOccurred())

		Expect(withTable.Estimates["8192"].VRAMBytes).To(BeNumerically("<", without.Estimates["8192"].VRAMBytes))
		// The table is still part of the model on disk.
		Expect(withTable.SizeBytes).To(Equal(uint64(40 * gib)))
	})
})
