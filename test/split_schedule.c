// Compile with cc test/split_schedule.c -lvulkan -o /tmp/split_schedule
// No device required. Mock queue completion makes early host reads visible.
#include <assert.h>
#include "../src/compute.c"
static int logbuf[64], used, src, dst, fail;
#define Q(n) ((VkQueue)(uintptr_t)(n))
#define CMD(n) ((VkCommandBuffer)(uintptr_t)(n))
VKAPI_ATTR VkResult VKAPI_CALL vkQueueSubmit(VkQueue queue,uint32_t n,const VkSubmitInfo *s,VkFence f) {
    assert(n==1 && !f);
    logbuf[used++]=queue==Q(1)?101:102;
    for(unsigned i=0;i<s->commandBufferCount;i++) {
        int id=(int)(uintptr_t)s->pCommandBuffers[i];
        if(id==20 && queue==Q(2)) assert(dst==77);
        logbuf[used++]=id;
    }
    return fail && queue==Q(2)?VK_ERROR_DEVICE_LOST:VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkQueueWaitIdle(VkQueue queue) {
    logbuf[used++]=queue==Q(1)?201:202;
    if(queue==Q(1)) src=77;
    return VK_SUCCESS;
}
#define EXPECT(...) do { int e[]={__VA_ARGS__}; assert(used==sizeof(e)/sizeof(int)); \
    assert(memcmp(logbuf,e,sizeof(e))==0); used=0; src=dst=0; } while(0)
int main(void) {
    Compute a={.queue=Q(1),.cmd=CMD(10)}, b={.queue=Q(2),.cmd=CMD(20)}, h={.queue=Q(2),.cmd=CMD(30)};
    Compute *groups[]={&a,&b,&h};
    a.extra[5]=CMD(11); b.extra[5]=CMD(21);
    a.extra[3]=CMD(12); b.extra[3]=CMD(22);
    b.bridges=1; b.bridge[0].cmd=b.cmd;
    b.bridge[0].from=&src; b.bridge[0].to=&dst; b.bridge[0].bytes=sizeof(src);
    assert(!citron_run_target(groups,3,1,0,7,1));
    EXPECT(101,11,12,10,102,21,22,201,102,20,30,202);
    assert(!citron_run_target(groups,3,0,0,-1,0));
    EXPECT(101,10,201,102,20,202);
    assert(!citron_run_chain(groups,2,5));
    EXPECT(101,12,102,22,201,202);
    fail=1;
    assert(citron_run_chain(groups,2,5)==VK_ERROR_DEVICE_LOST);
    EXPECT(101,12,102,22,201);
    fail=0;
    b.queue=h.queue=Q(1);
    assert(!citron_run_target(groups,3,1,0,7,1));
    EXPECT(101,11,21,12,22,10,20,30,201);
    puts("split schedule tests passed");
}
