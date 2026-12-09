import { CORE } from "./elements-core";
import { TEXT } from "./elements-text";
import type { AttributeSpec, ElementSpec, Group } from "./spec";

export type { AttributeSpec, ElementSpec, Group };

export const ELEMENTS: ElementSpec[] = [...CORE, ...TEXT];

export const ELEMENT_BY_NAME = new Map(ELEMENTS.map((element) => [element.name, element]));

/** Every element may carry an id, which annotations report as their nearest source. */
export const GLOBAL_ATTRIBUTES: AttributeSpec[] = [{ name: "xml:id", doc: "An id unique in the document; annotations name the nearest one." }];

export const GROUPS: Group[] = ["Structure", "Voice", "Prosody", "Timing", "Text", "Provider"];

/** The elements whose tag is complete alone. */
export const EMPTY_ELEMENTS = new Set(ELEMENTS.filter((element) => element.empty).map((element) => element.name));
