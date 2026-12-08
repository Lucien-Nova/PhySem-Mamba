import torch

from physem.knowledge import (
    honghu_family_text_sequences,
    swap_honghu_physical_groups,
    tensorize_honghu_family_knowledge,
)


PATH = "knowledge/reviewed/honghu_family_supervision.json"
WAVELENGTHS = torch.linspace(401.81, 999.28, 270)


def test_family_tensor_keeps_22_interface_rows_but_only_four_physical_groups():
    knowledge = tensorize_honghu_family_knowledge(PATH, WAVELENGTHS)
    assert knowledge.num_classes == 22
    assert len(set(knowledge.class_texts)) == 4
    assert len(set(knowledge.attribute_texts)) == 8
    # Fine labels inside the same physical group must be indistinguishable here.
    assert knowledge.class_texts[3] == knowledge.class_texts[5]
    assert knowledge.class_texts[6] == knowledge.class_texts[21]
    assert not knowledge.confusable_mask[3, 5]
    assert knowledge.confusable_mask[0, 3]


def test_family_swap_is_a_group_derangement_with_every_class_supervised():
    exact = tensorize_honghu_family_knowledge(PATH, WAVELENGTHS)
    swapped = swap_honghu_physical_groups(exact, PATH)
    assert swapped.num_classes == 22
    assert torch.equal(torch.unique(swapped.attribute_class_ids), torch.arange(22))
    for class_id in range(22):
        exact_text = tuple(
            text for text, owner in zip(exact.attribute_texts, exact.attribute_class_ids)
            if int(owner) == class_id
        )
        swapped_text = tuple(
            text for text, owner in zip(swapped.attribute_texts, swapped.attribute_class_ids)
            if int(owner) == class_id
        )
        assert exact_text != swapped_text


def test_family_text_sequence_never_contains_fine_class_names():
    class_texts, attributes = honghu_family_text_sequences(PATH)
    joined = " ".join((*class_texts, *attributes)).lower()
    for forbidden in ("cotton", "rape", "pakchoi", "cabbage", "lettuce", "carrot"):
        assert forbidden not in joined
