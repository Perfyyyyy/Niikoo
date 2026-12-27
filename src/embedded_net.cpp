#ifdef _WIN32
#define NET_SECTION ".section .rdata,\"dr\"\n"
#else
#define NET_SECTION ".section .rodata\n"
#endif

__asm__(NET_SECTION
        ".balign 64\n"
        ".globl g_netData\n"
        "g_netData:\n"
        ".incbin \"" NET_PATH "\"\n"
        ".globl g_netEnd\n"
        "g_netEnd:\n"
        ".text\n");
