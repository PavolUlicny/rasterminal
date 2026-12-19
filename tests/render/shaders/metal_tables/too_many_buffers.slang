// Every storage buffer binding is declared, 32 buffers, and only the last is used: slangc numbers
// the declared ones, so it lands at index 31, past the 31 a Metal stage has.

#define BUFFER(i) [[vk::binding(i, 0)]] RWStructuredBuffer<uint> buffer##i;
#define WRITE(i) buffer##i[id.x] = i;
#define EACH(m) m(0) m(1) m(2) m(3) m(4) m(5) m(6) m(7) m(8) m(9) m(10) m(11) m(12) m(13) m(14) m(15) \
    m(16) m(17) m(18) m(19) m(20) m(21) m(22) m(23) m(24) m(25) m(26) m(27) m(28) m(29) m(30) m(31)

EACH(BUFFER)

[shader("compute")]
[numthreads(1, 1, 1)]
void too_many_buffers(uint3 id: SV_DispatchThreadID)
{
    WRITE(31)
}
