#ifndef RENDOM_BINDINGS
#define RENDOM_BINDINGS
#define RENDOM_READ_BUFFER(Element, name, slot, set) [[vk::binding(slot, set)]] StructuredBuffer<Element> name
#endif
